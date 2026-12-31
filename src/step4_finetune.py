# -*- coding: utf-8 -*-
"""
step4_finetune.py — 第 4 步：句对微调（基线B 的更强版本 / 改进方法）

===========================================================
前 3 步都是「借用」别人训好的东西：
  TF-IDF 借的是词表统计，冻结句向量借的是别人学好的语义表示。
这一步不一样 —— **模型的参数会被真正改动**，让它针对「问答回避」
这个任务重新调整自己。

和第 3 步的区别只在一句话：
  第 3 步：编码器参数冻结，只训外面的逻辑回归
  第 4 步：编码器和分类头一起训

为什么值得做？
  论文 Table 3 里，微调后的 RoBERTa-base 直接三分类 F1 = 0.530，
  而冻结表示大约 0.47。这就是「让模型学你的任务」带来的差距。

关于模型选择：
  默认 roberta-base。理由是论文里它的成绩（0.530）明显高于
  DeBERTa-base（0.441），而且它不需要额外的 sentencepiece 依赖。
  想换 DeBERTa 就设环境变量：set FT_MODEL=microsoft/deberta-v3-base

运行：
    set HF_ENDPOINT=https://hf-mirror.com
    python src/step4_finetune.py
===========================================================
"""

import json
import os
import random
import time

# ⚠ 下面三行必须在 import transformers 之前设置，否则不生效。
# 本机网络到 HuggingFace 不稳，任何一次联网请求都可能抛
# ConnectTimeout / SSL: UNEXPECTED_EOF 直接把训练打崩。

# 1) transformers 6.x 默认开启 USE_HUB_KERNELS，会在 model.train() 时
#    联网下载"编译好的内核"。模型很小，用不上，关掉。
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# 2) 关掉遥测，少一次无用请求
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# 3) 模型已在本机缓存时，完全离线运行（不检查更新）。
#    换新模型时设 HF_OFFLINE=0 恢复联网下载。
_hf_cache = os.path.join(
    os.environ.get("HF_HOME",
                   os.path.join(os.path.expanduser("~"), ".cache", "huggingface")),
    "hub")
_model_dir = os.path.join(
    _hf_cache,
    "models--" + os.environ.get("FT_MODEL", "roberta-base").replace("/", "--"))
if os.environ.get("HF_OFFLINE", "1") != "0" and os.path.isdir(_model_dir):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import (FIGURE_DIR, LABELS, RESULT_DIR, banner, load_all,
                    plot_confusion, print_report, print_summary_table,
                    save_metrics, save_predictions)

SEED = 42
MODEL_NAME = os.environ.get("FT_MODEL", "roberta-base")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 数据集
# ============================================================

class QEvasionDataset(Dataset):
    """
    把 (问题, 回答, 标签) 变成模型能吃的东西。

    tokenizer 一次处理两段文本，会自动拼成：
        <s> 问题 </s></s> 回答 </s>
    这就是"句对"输入 —— 模型能通过 attention 直接比较两段的关系，
    而不是像第 3 步那样，先各自压成一个向量再拼。
    """

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.texts_a = df["text_a"].tolist()
        self.texts_b = df["text_b"].tolist()
        self.labels = df["label"].tolist()
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        enc = self.tok(
            self.texts_a[i],
            self.texts_b[i],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


# ============================================================
# 训练与评估
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_true, all_prob = [], [], []
    total_loss = 0.0
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, labels=labels)
        total_loss += out.loss.item()
        prob = torch.softmax(out.logits.float(), dim=-1)
        all_prob.append(prob.cpu().numpy())
        all_pred.append(prob.argmax(dim=-1).cpu().numpy())
        all_true.append(labels.cpu().numpy())
    return (np.concatenate(all_true), np.concatenate(all_pred),
            np.concatenate(all_prob), total_loss / max(len(loader), 1))


def macro_f1_of(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, labels=[0, 1, 2],
                          average="macro", zero_division=0))


def main():
    banner("环境检查")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"  torch {torch.__version__}   设备 {device}")
    if cuda:
        print(f"  GPU {torch.cuda.get_device_name(0)}"
              f"  显存 {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"  混合精度 bf16 可用 "
              f"{torch.cuda.is_bf16_supported()}")
    else:
        print("  ⚠ 没有可用 GPU，会用 CPU 训练，可能要几小时。")
        print("    建议先按运行说明装 cu128 版 torch。")

    set_seed(SEED)

    # ---------- 超参（可用环境变量覆盖） ----------
    max_len = int(os.environ.get("FT_MAXLEN", 384))
    batch_size = int(os.environ.get("FT_BATCH", 16 if cuda else 4))
    grad_accum = int(os.environ.get("FT_ACCUM", 2 if cuda else 4))
    epochs = int(os.environ.get("FT_EPOCHS", 3))
    lr = float(os.environ.get("FT_LR", 2e-5))

    banner("超参数")
    print(f"  模型        {MODEL_NAME}")
    print(f"  最大长度    {max_len}")
    print(f"  batch       {batch_size}（梯度累积 {grad_accum} → 等效 {batch_size * grad_accum}）")
    print(f"  轮数        {epochs}")
    print(f"  学习率      {lr}")
    print(f"  随机种子    {SEED}")

    # ---------- 数据 ----------
    train, test = load_all()

    # 冒烟测试用：只取前 N 条，验证代码能跑通（不影响正式实验）
    limit = int(os.environ.get("FT_LIMIT", 0))
    if limit:
        train = train.head(limit).copy()
        test = test.head(max(limit // 3, 12)).copy()
        print(f"\n  [冒烟测试模式] 只用了 train {len(train)} / test {len(test)} 条")

    # ---------- 从训练集切出验证集 ----------
    # 为什么必须切：如果用测试集来挑「第几轮最好」，就等于提前看了答案，
    # 报告里的测试分数会虚高。测试集只能在最后用一次。
    # 按 title 分组切，避免同一场采访同时出现在训练和验证里（同源泄漏）。
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    use_group = train["title"].nunique() >= 20 and (train["title"] != "").all()
    if use_group:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=SEED)
        tr_idx, dev_idx = next(gss.split(train, groups=train["title"]))
    else:
        tr_idx, dev_idx = train_test_split(
            np.arange(len(train)), test_size=0.12, random_state=SEED,
            stratify=train["label"],
        )
    sub_train = train.iloc[tr_idx].reset_index(drop=True)
    dev = train.iloc[dev_idx].reset_index(drop=True)

    print(f"\n  训练集 {len(train)} 条 → 实train {len(sub_train)} / dev {len(dev)}"
          f"（{'按 title 分组切' if use_group else '按标签分层切'}）")
    if use_group:
        overlap = set(sub_train["title"]) & set(dev["title"])
        print(f"    两边 title 重叠 {len(overlap)} 个 → "
              f"{'有泄漏' if overlap else '无泄漏 ✅'}")

    banner(f"加载模型与分词器 {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3
    ).to(device)
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  参数量 {n_param:.0f} M")

    # 截断比例（报告局限性里要提）
    lens = [len(tokenizer.encode(a, b, truncation=False, verbose=False))
            for a, b in zip(train["text_a"].head(500), train["text_b"].head(500))]
    trunc_rate = float(np.mean([x > max_len for x in lens]))
    print(f"  抽样 500 条，超长被截断的比例约 {trunc_rate * 100:.1f}%")

    train_ds = QEvasionDataset(sub_train, tokenizer, max_len)
    dev_ds = QEvasionDataset(dev, tokenizer, max_len)
    test_ds = QEvasionDataset(test, tokenizer, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0)

    # ---------- 优化器与调度 ----------
    # 类别权重：默认开启（balanced），用 FT_BALANCED=0 可以关掉做消融
    balanced = os.environ.get("FT_BALANCED", "1") == "1"
    counts = sub_train["label"].value_counts().reindex([0, 1, 2]).fillna(0).to_numpy()
    if balanced:
        w = torch.tensor((counts.sum() / (3 * np.maximum(counts, 1))), dtype=torch.float32)
        print(f"  类别权重 {np.round(w.numpy(), 3).tolist()}  （balanced 开启）")
        loss_fn = nn.CrossEntropyLoss(weight=w.to(device))
    else:
        print("  类别权重 全部 1.0  （balanced 已关闭）")
        loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(len(train_loader) // grad_accum, 1)
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    # ---------- 训练循环 ----------
    banner("开始训练")
    use_amp = cuda and torch.cuda.is_bf16_supported()
    curve = []
    best = {"macro_f1": -1.0, "epoch": -1}
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        optimizer.zero_grad()
        t0 = time.time()

        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(**batch).logits
                    loss = loss_fn(logits, labels)
            else:
                logits = model(**batch).logits
                loss = loss_fn(logits, labels)

            loss = loss / grad_accum
            loss.backward()

            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            running += loss.item() * grad_accum

            if step % 50 == 0 or step == len(train_loader):
                speed = step / (time.time() - t0)
                print(f"    epoch {epoch}  step {step}/{len(train_loader)}"
                      f"  loss {running / step:.4f}  {speed:.1f} it/s")

        # 每轮只在 dev 上评估（dev 是训练集里切出来的，测试集留到最后）
        d_true, d_pred, _, dev_loss = evaluate(model, dev_loader, device)
        dev_f1 = macro_f1_of(d_true, d_pred)
        train_loss = running / len(train_loader)
        curve.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                      "dev_loss": round(dev_loss, 4),
                      "dev_macro_f1": round(dev_f1, 4),
                      "sec": round(time.time() - t0, 1)})
        print(f"  → epoch {epoch}: train_loss {train_loss:.4f}"
              f"  dev_loss {dev_loss:.4f}  dev_Macro-F1 {dev_f1:.4f}")

        if dev_f1 > best["macro_f1"]:
            best = {"macro_f1": dev_f1, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    total_min = (time.time() - t_start) / 60
    print(f"\n  训练完成，总耗时 {total_min:.1f} 分钟")
    print(f"  按 dev 挑出的最佳轮数：epoch {best['epoch']}，dev Macro-F1 {best['macro_f1']:.4f}")

    # ---------- 用最佳轮次的权重，在测试集上评一次 ----------
    if "best_state" in locals():
        model.load_state_dict(best_state)

    # ---------- 落盘保存权重，供跨场景迁移实验复用 ----------
    # 原先只把 best_state 留在内存里，训练进程一退出权重就没了，
    # 迁移实验因此无模型可加载。设了 FT_SAVE_DIR 才保存，不影响原流程。
    save_dir = os.environ.get("FT_SAVE_DIR", "").strip()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        side = {
            "source_task": "QEvasion",
            "num_labels": len(LABELS),
            "labels": LABELS,
            "base_model": MODEL_NAME,
            "best_epoch": best["epoch"],
            "dev_macro_f1": round(best["macro_f1"], 4),
            "class_weight": "balanced" if balanced else "none",
            "max_len": max_len,
            "seed": SEED,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(os.path.join(save_dir, "train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(side, f, ensure_ascii=False, indent=2)
        print(f"  权重已保存 → {save_dir}")

    print("  载入最佳权重，在测试集上评估（全程只用这一次）…")
    best_true, best_pred, best_prob, test_loss = evaluate(model, test_loader, device)

    # ---------- 结果 ----------
    tag = MODEL_NAME.split("/")[-1].replace(".", "").replace("-", "_")
    suffix = os.environ.get("FT_TAG", "").strip()
    model_tag = f"ft_{tag}" + (f"_{suffix}" if suffix else "")
    m = print_report(best_true, best_pred, f"{MODEL_NAME}（微调{suffix and '·' + suffix or ''}）")

    m["runtime_sec"] = round(total_min * 60, 1)
    m["best_epoch"] = best["epoch"]
    m["dev_macro_f1"] = round(best["macro_f1"], 4)
    m["train_curve"] = curve
    m["truncation_rate"] = round(trunc_rate, 4)
    m["split"] = {"train": len(sub_train), "dev": len(dev), "test": len(test)}
    m["config"] = {
        "model": MODEL_NAME,
        "max_len": max_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "epochs": epochs,
        "lr": lr,
        "optimizer": "AdamW(wd=0.01)",
        "scheduler": "linear warmup 10%",
        "amp": "bf16" if use_amp else "fp32",
        "class_weight": "balanced" if balanced else "none",
        "dev_split": "12% 按 title 分组" if use_group else "12% 按标签分层",
        "seed": SEED,
    }

    save_predictions(model_tag, test["id"].tolist(), best_true, best_pred, best_prob)
    save_metrics(model_tag, m)
    fig_suffix = f"_{suffix}" if suffix else ""
    plot_confusion(m["confusion_matrix"], f"混淆矩阵 — {MODEL_NAME} 微调{suffix and '（' + suffix + '）' or ''}",
                   FIGURE_DIR / f"confusion_finetune{fig_suffix}.png")

    # ---------- 学习曲线 ----------
    plot_curve(curve, model_tag, f"fig3_learning_curve{fig_suffix}.png")

    # ---------- 汇总 ----------
    print_summary_table()
    banner("这一步说明了什么")
    print("""
  微调相对冻结表示的提升，要看两件事：
    1. 总分涨了多少（Macro-F1 的差值）
    2. 涨在哪个类别上 —— 如果涨在 Clear Reply，说明模型真的学会了
       「字面像回答、实质在绕」这种需要跨段推理的边界；
       如果只涨在 Ambivalent，可能只是更会押多数类。

  如果你的微调结果反而低于冻结基线，不要藏，直接写进报告：
  这通常意味着数据量太小（3448 条）或超参不合适，
  而且论文里也出现过类似现象——这本身就是一个有价值的结论。
""")


def plot_curve(curve, model_tag: str, _curve_name: str = "fig3_learning_curve.png") -> None:
    """画学习曲线：训练 loss 降、测试 Macro-F1 怎么变。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ep = [c["epoch"] for c in curve]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
    ax1.plot(ep, [c["train_loss"] for c in curve], marker="o", color="#185FA5",
             label="训练 loss")
    ax1.plot(ep, [c.get("dev_loss", float("nan")) for c in curve], marker="s",
             color="#888780", linestyle="--", label="验证 loss")
    ax1.set_xlabel("训练轮数")
    ax1.set_ylabel("损失")
    ax1.set_xticks(ep)

    ax2 = ax1.twinx()
    ax2.plot(ep, [c.get("dev_macro_f1", float("nan")) for c in curve], marker="^",
             color="#0F6E56", linewidth=2, label="验证 Macro-F1")
    ax2.set_ylabel("Macro-F1", color="#0F6E56")
    ax2.tick_params(axis="y", colors="#0F6E56")

    ax1.set_title(f"学习曲线 — {model_tag}", fontsize=11)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)

    fig.tight_layout()
    p = FIGURE_DIR / _curve_name
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  学习曲线 → {p.relative_to(p.parent.parent)}")


if __name__ == "__main__":
    main()
