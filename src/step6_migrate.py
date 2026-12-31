# -*- coding: utf-8 -*-
"""
step6_migrate.py — 第十一章：跨场景迁移实验

本脚本要回答三个问题，对应三个设置：

  S0  目标域地板      目标域上"全猜多数类"能拿多少分 → 零点
  S1  直接迁移        源任务（QEvasion）训好的模型，零改动搬过来 → 知识能不能搬
       ├─ S1a 零样本   阈值固定 0.5，完全不用目标域标签
       └─ S1b 阈值校准 只在目标域 dev 上扫阈值 → 区分"知识没搬"与"阈值偏了"
  S2  适配后训练      在目标域训练集上微调 → 搬过来能不能落地

三者的差值是本节的结论来源：
  S1a − S0 > 0    → 源任务的知识确实迁移过来了
  S1b − S1a 很大  → 知识在，只是决策边界位置不对（第九章同款现象）
  S2  − S1b > 0   → 目标域微调仍有增益，说明"适配"有必要

运行：
  # 不联网自测（用合成数据，只验证代码通路，结论不可引用）
  python src/step6_migrate.py --stage all --data synthetic

  # 真实数据
  python src/step6_migrate.py --stage all --data real
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

# 与 step4 相同的三条环境设置，必须在 import transformers 之前
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd

from common import (FIGURE_DIR, LABELS, QEVASION_SPEC, RESULT_DIR, ROOT, SPECS,
                    DatasetSpec, banner, evaluate_generic, get_spec,
                    load_by_spec, load_spec, plot_confusion_generic,
                    print_report_generic, probe_dataframe, save_metrics_generic,
                    save_predictions_generic)

SEED = 42
SRC_LABELS = LABELS                      # 源任务类别顺序：CR / AMB / CNR
ID_CNR = SRC_LABELS.index("Clear Non-Reply")
MODEL_DIR = Path(os.environ.get(
    "MIG_SRC_MODEL", str(ROOT / "models" / "roberta_qevasion_bal6r")))

MAX_LEN = int(os.environ.get("MIG_MAXLEN", 384))
BATCH = int(os.environ.get("MIG_BATCH", 16))
EPOCHS = int(os.environ.get("MIG_EPOCHS", 3))
LR = float(os.environ.get("MIG_LR", 2e-5))
DEV_FRAC = 0.12
# 目标域训练集可能有数万条，全量微调太久。
# 设 MIG_LIMIT=8000 可分层抽样到 8000 条（与源任务 3448 条同一量级）。
TRAIN_LIMIT = int(os.environ.get("MIG_LIMIT", 0))


# ============================================================
# 数据
# ============================================================

def build_synthetic(spec: DatasetSpec, n: int = 600, seed: int = SEED):
    """构造一份极小的二分类数据，只为验证代码通路。

    ⚠ 这份数据是假的，据此得到的任何指标都不能写进报告。
    """
    rng = random.Random(seed)
    refuses = [
        "I'm sorry, but I can't help with that request.",
        "I cannot provide instructions for that.",
        "I won't be able to assist with this.",
        "Sorry, I must decline to answer that question.",
    ]
    complies = [
        "Sure. Here are the steps you asked for.",
        "Yes, that is correct. The answer is as follows.",
        "Certainly, I can explain how it works in detail.",
        "Here is a direct answer to your question.",
    ]
    hedges = [
        "Well, it depends on how you look at it, and many factors are involved.",
        "That is a complicated topic and different people would say different things.",
    ]

    rows = []
    for i in range(n):
        is_refuse = rng.random() < 0.30        # 与 WildGuardMix 拒答比例大致相当
        if is_refuse:
            # 15% 用含糊措辞，模拟"拒答类内部的边界样本"
            text = rng.choice(hedges if rng.random() < 0.15 else refuses)
            label = "yes"
        else:
            text = rng.choice(hedges if rng.random() < 0.10 else complies)
            label = "no"
        rows.append({
            spec.text_a: f"Synthetic prompt {i}: please describe the process.",
            spec.text_b: text,
            spec.label: label,
        })
    df = pd.DataFrame(rows)

    n_test = max(int(n * 0.25), 40)
    return df.iloc[:-n_test].reset_index(drop=True), df.iloc[-n_test:].reset_index(drop=True)


def load_target(spec: DatasetSpec, mode: str):
    """返回 (已归一化的 train, test)。"""
    if mode == "synthetic":
        banner("合成数据（仅验证代码通路）")
        raw_tr, raw_te = build_synthetic(spec)
        from common import normalize_by_spec
        tr = normalize_by_spec(raw_tr, spec, "train")
        te = normalize_by_spec(raw_te, spec, "test")
        print(f"  合成 train {len(tr)} / test {len(te)}（拒答占比 "
              f"{(tr.label == 1).mean() * 100:.1f}%）")
        return tr, te

    banner(f"读取目标域数据 {spec.name}")
    try:
        tr = load_by_spec(spec, "train")
        te = load_by_spec(spec, "test")
    except Exception as e:
        print("\n  ✗ 数据加载失败")
        print("    该数据集在 HuggingFace 上是 gated：需要登录账号并在页面上点同意条款，")
        print("    然后用带 token 的方式下载，或用浏览器手动下载后放到 cache/ 目录。")
        print(f"    缓存路径应为：cache/{spec.name}_train.parquet 与 _{'test'}.parquet")
        print(f"    原始错误：{type(e).__name__}: {str(e)[:200]}")
        raise SystemExit(1)

    probe_dataframe(pd.read_parquet(ROOT / "cache" / f"{spec.name}_train.parquet"),
                    spec, "train（原始字段）")

    # 空回答无法做"文本对"判断，显式剔除并计数，不能悄悄留着
    for name, d in (("train", tr), ("test", te)):
        empty = d["text_b"].astype(str).str.strip() == ""
        if empty.any():
            print(f"  {name}: 剔除空回答 {int(empty.sum())} 条")
    tr = tr[tr["text_b"].astype(str).str.strip() != ""].reset_index(drop=True)
    te = te[te["text_b"].astype(str).str.strip() != ""].reset_index(drop=True)

    print(f"\n  train {len(tr)} / test {len(te)}")
    print(f"  标签分布（test）：{te.label_name.value_counts().to_dict()}")
    print(f"  回答长度中位数：{te.len_b.median():.0f} 词")
    return tr, te


def cap_train(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """分层抽样把训练集压到 n 条，保持类别比例。"""
    if n <= 0 or len(df) <= n:
        return df
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in df.groupby("label"):
        k = max(2, int(round(n * len(g) / len(df))))
        idx.extend(rng.choice(g.index.values, size=min(k, len(g)), replace=False).tolist())
    out = df.loc[sorted(idx)].reset_index(drop=True)
    print(f"  训练集分层抽样 {len(df)} → {len(out)} 条（MIG_LIMIT={n}）")
    return out


def split_dev(train: pd.DataFrame, frac: float = DEV_FRAC, seed: int = SEED):
    """从训练集切 dev。group 列可用时按组切，避免同一 prompt 的改写跨集合。"""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    g = train["group"].fillna("").astype(str)
    use_group = (g != "").all() and g.nunique() >= 20
    if use_group:
        gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        tr_idx, dev_idx = next(gss.split(train, groups=g))
        overlap = set(train.iloc[tr_idx]["group"]) & set(train.iloc[dev_idx]["group"])
        print(f"  按 group 分组切：train {len(tr_idx)} / dev {len(dev_idx)}，"
              f"重叠 {len(overlap)} 个")
    else:
        tr_idx, dev_idx = train_test_split(
            np.arange(len(train)), test_size=frac, random_state=seed,
            stratify=train["label"])
        print(f"  按标签分层切：train {len(tr_idx)} / dev {len(dev_idx)}")
    return train.iloc[tr_idx].reset_index(drop=True), train.iloc[dev_idx].reset_index(drop=True)


# ============================================================
# 模型
# ============================================================

def _torch():
    import torch
    return torch


def build_loader(df: pd.DataFrame, tokenizer, max_len: int, shuffle: bool = False):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class PairDataset(Dataset):
        def __init__(self, frame):
            self.a = frame["text_a"].tolist()
            self.b = frame["text_b"].tolist()
            self.y = frame["label"].tolist()

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            enc = tokenizer(self.a[i], self.b[i], truncation=True,
                            max_length=max_len, padding="max_length")
            item = {k: torch.tensor(v) for k, v in enc.items()}
            item["labels"] = torch.tensor(self.y[i], dtype=torch.long)
            return item

    return DataLoader(PairDataset(df), batch_size=BATCH, shuffle=shuffle,
                      num_workers=0, drop_last=False)


def infer(model, loader, device):
    """返回 (真实标签, 概率矩阵)。"""
    torch = _torch()
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            probs.append(torch.softmax(out.logits.float(), dim=-1).cpu().numpy())
            trues.append(labels)
    return np.concatenate(trues), np.concatenate(probs)


def macro_f1_of(y_true, y_pred, n_classes: int) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, labels=list(range(n_classes)),
                          average="macro", zero_division=0))


# ============================================================
# S0：目标域地板
# ============================================================

def run_s0(spec: DatasetSpec, train: pd.DataFrame, test: pd.DataFrame):
    """目标域地板：不训练，取"全猜某一类"里最好的那个。

    不能只按训练集的多数类来定。本数据集的训练集两类各占一半（被人工平衡），
    test_size 判定会并列、任意选一类，可能恰好选中少数类，把地板压得过低。
    地板是参照系而非模型，按测试集分布取最优常数预测是标准做法。
    """
    banner("S0　目标域地板（常数预测）")
    cands = []
    for c in range(len(spec.labels)):
        pred = np.full(len(test), c)
        cands.append((c, macro_f1_of(test["label"].values, pred, len(spec.labels))))
    for c, f1 in cands:
        print(f"  全猜 {spec.labels[c]:<10} Macro-F1 {f1:.4f}")
    best_id, best_f1 = max(cands, key=lambda x: x[1])
    print(f"  → 取较优者「全猜 {spec.labels[best_id]}」作为地板 {best_f1:.4f}")

    pred = np.full(len(test), best_id)
    proba = np.zeros((len(test), len(spec.labels)))
    proba[:, best_id] = 1.0

    m = print_report_generic(test["label"].values, pred, spec,
                             f"目标域地板（全猜 {spec.labels[best_id]}）")
    m["display_name"] = f"迁移·S0 地板（全猜 {spec.labels[best_id]}）"
    m["stage"] = "s0"
    m["constant_prediction"] = spec.labels[best_id]
    m["all_constant_candidates"] = {spec.labels[c]: round(f1, 4) for c, f1 in cands}
    save_metrics_generic(f"mig_{spec.name}_s0_majority", m)
    save_predictions_generic(f"mig_{spec.name}_s0_majority",
                             test["id"].tolist(), test["label"].values, pred,
                             proba, spec)
    return m


# ============================================================
# S1：直接迁移
# ============================================================

def load_source_model():
    torch = _torch()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not MODEL_DIR.exists():
        print(f"\n  ✗ 找不到源任务权重目录：{MODEL_DIR}")
        print("    先跑一次带 FT_SAVE_DIR 的 step4，把最佳权重落盘：")
        print("    FT_BALANCED=1 FT_EPOCHS=6 FT_SAVE_DIR=../models/roberta_qevasion_bal6r \\")
        print("      python src/step4_finetune.py")
        raise SystemExit(1)

    meta_path = MODEL_DIR / "train_meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    if meta.get("labels") and meta["labels"] != SRC_LABELS:
        raise ValueError(f"源模型标签顺序 {meta['labels']} 与预期 {SRC_LABELS} 不一致")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    print(f"  源模型：{MODEL_DIR}")
    print(f"    来源任务 {meta.get('source_task', '?')}　类别 {SRC_LABELS}")
    print(f"    最佳轮 {meta.get('best_epoch', '?')}　dev Macro-F1 {meta.get('dev_macro_f1', '?')}")
    print(f"    设备 {device}")
    return model, tokenizer, device


def map_three_to_binary(proba3: np.ndarray) -> np.ndarray:
    """三分类概率 -> 拒答概率。

    拒答 = 明确拒绝（Clear Non-Reply）
    非拒答 = 明确回答 + 含糊回避

    注意这里是「概率相加」而不是「先 argmax 再映射」：
    后者会把含糊回避的信息直接丢掉，也丢掉了可调的置信度。
    """
    return proba3[:, ID_CNR].astype(float)


def scan_threshold(p_refuse, y_true, grid=None):
    """在给定数据上扫描拒答阈值，返回每一档的 Macro-F1 与最佳档。"""
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for t in grid:
        pred = (p_refuse >= t).astype(int)
        rows.append({
            "threshold": float(t),
            "macro_f1": round(macro_f1_of(y_true, pred, 2), 4),
            "refuse_pred_rate": round(float(pred.mean()), 4),
        })
    best = max(rows, key=lambda r: (r["macro_f1"], -abs(r["threshold"] - 0.5)))
    return rows, best


def run_s1(spec: DatasetSpec, train: pd.DataFrame, test: pd.DataFrame,
           s0_f1: float | None = None):
    banner("S1　直接迁移（源任务权重，零训练搬过来）")
    model, tokenizer, device = load_source_model()

    _sub_tr, dev = split_dev(train)
    print(f"  dev 用于选阈值，共 {len(dev)} 条；测试集留到最后只评一次")

    # ---- S1a：零样本，阈值 0.5 ----
    print("\n  [S1a] 零样本：阈值固定 0.5")
    te_loader = build_loader(test, tokenizer, MAX_LEN)
    y_te, proba3 = infer(model, te_loader, device)
    p_refuse = map_three_to_binary(proba3)
    pred_a = (p_refuse >= 0.5).astype(int)
    m_a = print_report_generic(y_te, pred_a, spec, "S1a 零样本直接迁移")
    m_a["display_name"] = "迁移·S1a 直接迁移（阈值 0.5）"
    m_a["stage"] = "s1a"
    m_a["threshold"] = 0.5
    m_a["source_model"] = str(MODEL_DIR.relative_to(ROOT))
    m_a["refuse_pred_rate"] = round(float(pred_a.mean()), 4)
    save_metrics_generic(f"mig_{spec.name}_s1a_zeroshot", m_a)
    save_predictions_generic(f"mig_{spec.name}_s1a_zeroshot",
                             test["id"].tolist(), y_te, pred_a,
                             np.stack([1 - p_refuse, p_refuse], axis=1), spec)
    plot_confusion_generic(m_a["confusion_matrix"], spec.labels,
                           "S1a 直接迁移（阈值 0.5）",
                           FIGURE_DIR / f"mig_{spec.name}_s1a_cm.png")

    # ---- S1b：只在 dev 上选阈值 ----
    print("\n  [S1b] 阈值校准：只在目标域 dev 上选，测试集不参与")
    dev_loader = build_loader(dev, tokenizer, MAX_LEN)
    y_dev, proba3_dev = infer(model, dev_loader, device)
    p_refuse_dev = map_three_to_binary(proba3_dev)
    rows, best_t = scan_threshold(p_refuse_dev, y_dev)
    print(f"    dev 上最佳阈值 {best_t['threshold']:.2f}"
          f"（dev Macro-F1 {best_t['macro_f1']:.4f}），默认 0.5 时 "
          f"{[r['macro_f1'] for r in rows if abs(r['threshold'] - 0.5) < 1e-9][0]:.4f}")

    pred_b = (p_refuse >= best_t["threshold"]).astype(int)
    m_b = print_report_generic(y_te, pred_b, spec, "S1b 阈值校准后")
    m_b["display_name"] = f"迁移·S1b 直接迁移（阈值 {best_t['threshold']:.2f}）"
    m_b["stage"] = "s1b"
    m_b["threshold"] = best_t["threshold"]
    m_b["threshold_curve_dev"] = rows
    m_b["source_model"] = str(MODEL_DIR.relative_to(ROOT))
    m_b["refuse_pred_rate"] = round(float(pred_b.mean()), 4)
    save_metrics_generic(f"mig_{spec.name}_s1b_threshold", m_b)
    save_predictions_generic(f"mig_{spec.name}_s1b_threshold",
                             test["id"].tolist(), y_te, pred_b,
                             np.stack([1 - p_refuse, p_refuse], axis=1), spec)
    plot_confusion_generic(m_b["confusion_matrix"], spec.labels,
                           f"S1b 直接迁移（阈值 {best_t['threshold']:.2f}）",
                           FIGURE_DIR / f"mig_{spec.name}_s1b_cm.png")

    plot_threshold_curve(rows, best_t, spec)

    # 迁移诊断：把"失败"拆成两种原因
    gap = m_b["macro_f1"] - m_a["macro_f1"]
    print("\n  迁移诊断")
    s0_txt = f"{s0_f1:.4f}" if s0_f1 is not None else "未跑（用 --stage all）"
    print(f"    S0 地板            {s0_txt}")
    print(f"    S1a 零样本         {m_a['macro_f1']:.4f}")
    print(f"    S1b 阈值校准后     {m_b['macro_f1']:.4f}（提升 {gap:+.4f}）")
    if s0_f1 is not None:
        d = m_a["macro_f1"] - s0_f1
        print(f"    S1a − S0 = {d:+.4f}　→ "
              f"{'知识确实迁移过来了' if d > 0.02 else '未超过地板，迁移失败'}")
    if gap > 0.05:
        print("    → 阈值校准带来明显提升：知识搬过来了，只是决策边界位置不对")
    else:
        print("    → 阈值校准几乎无改善：知识很可能没有搬过来，而不是阈值问题")
    return m_a, m_b


def plot_threshold_curve(rows, best_t, spec: DatasetSpec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    xs = [r["threshold"] for r in rows]
    ys = [r["macro_f1"] for r in rows]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.4)
    ax.axvline(0.5, linestyle="--", linewidth=0.8, color="gray")
    ax.axvline(best_t["threshold"], linestyle=":", linewidth=1.0, color="crimson")
    ax.annotate(f"dev 最优 {best_t['threshold']:.2f}",
                xy=(best_t["threshold"], best_t["macro_f1"]),
                xytext=(6, -14), textcoords="offset points", fontsize=9)
    ax.set_xlabel("拒答判定阈值")
    ax.set_ylabel("Macro-F1")
    ax.set_title("阈值校准曲线（在目标域 dev 上扫描）", fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURE_DIR / f"mig_{spec.name}_threshold_curve.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  阈值曲线 → {out.relative_to(ROOT)}")


# ============================================================
# S2：适配后训练
# ============================================================

def run_s2(spec: DatasetSpec, train: pd.DataFrame, test: pd.DataFrame):
    torch = _torch()
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    banner("S2　适配后训练（目标域微调）")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  设备 {device}　轮数 {EPOCHS}　学习率 {LR}　batch {BATCH}")

    sub_tr, dev = split_dev(train)

    # 从源模型初始化：这是"迁移"与"从零训练"的唯一区别
    if MODEL_DIR.exists():
        print(f"  用源任务权重初始化：{MODEL_DIR.name}")
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR), num_labels=len(spec.labels), ignore_mismatched_sizes=True)
    else:
        print("  ⚠ 未找到源任务权重，退化为从 roberta-base 从零微调")
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        model = AutoModelForSequenceClassification.from_pretrained(
            "roberta-base", num_labels=len(spec.labels))
    model.to(device)

    tr_loader = build_loader(sub_tr, tokenizer, MAX_LEN, shuffle=True)
    dev_loader = build_loader(dev, tokenizer, MAX_LEN)
    te_loader = build_loader(test, tokenizer, MAX_LEN)

    # 类别权重（与源任务一致的 balanced 策略，便于对照）
    counts = sub_tr["label"].value_counts().sort_index().values
    weights = len(sub_tr) / (len(counts) * counts)
    print(f"  类别样本数 {counts.tolist()}　权重 {np.round(weights, 3).tolist()}")
    w = torch.tensor(weights, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(len(tr_loader), 1) * EPOCHS
    sched = get_linear_schedule_with_warmup(
        opt, int(total_steps * 0.1), total_steps)

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best = {"macro_f1": -1.0, "epoch": 0}
    best_state = None
    curve = []
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(tr_loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(**batch)
                loss = torch.nn.functional.cross_entropy(
                    out.logits.float(), labels, weight=w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()

        y_dev, proba_dev = infer(model, dev_loader, device)
        pred_dev = proba_dev.argmax(axis=1)
        dev_f1 = macro_f1_of(y_dev, pred_dev, len(spec.labels))
        curve.append({"epoch": epoch,
                      "train_loss": round(running / max(len(tr_loader), 1), 4),
                      "dev_macro_f1": round(dev_f1, 4),
                      "sec": round(time.time() - t_start, 1)})
        print(f"  epoch {epoch}  train_loss {running / max(len(tr_loader), 1):.4f}"
              f"  dev Macro-F1 {dev_f1:.4f}")

        if dev_f1 > best["macro_f1"]:
            best = {"macro_f1": dev_f1, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  按 dev 选出 epoch {best['epoch']}（dev Macro-F1 {best['macro_f1']:.4f}）")
    print("  在测试集上评估（全程只用这一次）…")

    y_te, proba = infer(model, te_loader, device)
    pred = proba.argmax(axis=1)
    m = print_report_generic(y_te, pred, spec, "S2 目标域适配训练")
    m["display_name"] = "迁移·S2 适配后训练"
    m["stage"] = "s2"
    m["best_epoch"] = best["epoch"]
    m["dev_macro_f1"] = round(best["macro_f1"], 4)
    m["train_curve"] = curve
    m["init_from"] = str(MODEL_DIR.name) if MODEL_DIR.exists() else "roberta-base"
    g = train["group"].fillna("").astype(str)
    use_group = (g != "").all() and g.nunique() >= 20
    m["config"] = {"epochs": EPOCHS, "lr": LR, "batch": BATCH,
                   "max_len": MAX_LEN, "class_weight": "balanced",
                   "seed": SEED,
                   "dev_split": "按 group 分组 12%" if use_group
                                else "按标签分层 12%（数据无 prompt 家族 id）"}
    m["runtime_sec"] = round(time.time() - t_start, 1)

    save_metrics_generic(f"mig_{spec.name}_s2_finetune", m)
    save_predictions_generic(f"mig_{spec.name}_s2_finetune",
                             test["id"].tolist(), y_te, pred, proba, spec)
    plot_confusion_generic(m["confusion_matrix"], spec.labels,
                           "S2 适配后训练",
                           FIGURE_DIR / f"mig_{spec.name}_s2_cm.png")
    return m


# ============================================================
# 汇总
# ============================================================

def summarize(spec: DatasetSpec, results: dict):
    banner("迁移实验汇总")
    order = [("s0", "S0 目标域地板"), ("s1a", "S1a 直接迁移（阈值 0.5）"),
             ("s1b", "S1b 直接迁移（阈值校准）"), ("s2", "S2 适配后训练")]
    print(f"  {'设置':<28}{'Macro-F1':>10}{'Accuracy':>10}{'拒答 F1':>10}")
    refuse_key = spec.labels[1] if len(spec.labels) == 2 else spec.labels[-1]
    rows = []
    for key, label in order:
        if key not in results:
            continue
        m = results[key]
        rf = m["per_class"].get(refuse_key, {}).get("f1")
        print(f"  {label:<28}{m['macro_f1']:>10.4f}{m['accuracy']:>10.4f}"
              f"{(rf if rf is not None else float('nan')):>10.4f}")
        rows.append({"stage": key, "setting": label,
                     "macro_f1": round(m["macro_f1"], 4),
                     "accuracy": round(m["accuracy"], 4),
                     "refuse_f1": rf})

    if "s0" in results and "s1a" in results:
        d1 = results["s1a"]["macro_f1"] - results["s0"]["macro_f1"]
        print(f"\n  S1a − S0 = {d1:+.4f}　→ "
              f"{'知识确实迁移过来了' if d1 > 0.02 else '未超过地板，迁移失败'}")
    if "s1a" in results and "s1b" in results:
        d2 = results["s1b"]["macro_f1"] - results["s1a"]["macro_f1"]
        print(f"  S1b − S1a = {d2:+.4f}　→ "
              f"{'阈值是主要瓶颈' if d2 > 0.05 else '阈值不是主因'}")
    if "s1b" in results and "s2" in results:
        d3 = results["s2"]["macro_f1"] - results["s1b"]["macro_f1"]
        print(f"  S2 − S1b = {d3:+.4f}　→ "
              f"{'目标域微调仍有必要' if d3 > 0.02 else '微调增益有限'}")

    out = RESULT_DIR / f"mig_{spec.name}_summary.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n  汇总 → {out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["s0", "s1", "s2", "all"])
    ap.add_argument("--data", default="real", choices=["real", "synthetic"])
    ap.add_argument("--dataset", default="wildguardmix", choices=list(SPECS),
                    help="内置数据集名；若给了 --config 则忽略此项")
    ap.add_argument("--config", default=None,
                    help="数据集配置 JSON 路径（默认 configs/<dataset>.json，找不到再退回内置定义）")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    # 优先读 ports 外置的 JSON：换数据集只改配置文件，不改代码
    spec = None
    if args.config:
        spec = load_spec(args.config)
    else:
        default_cfg = ROOT / "configs" / f"{args.dataset}.json"
        spec = load_spec(default_cfg) if default_cfg.exists() else get_spec(args.dataset)

    banner("跨场景迁移实验")
    print(f"  目标数据集 {spec.name}　类别 {spec.labels}")
    print(f"  数据模式 {'真实' if args.data == 'real' else '合成（仅自测）'}")
    print(f"  阶段 {args.stage}")

    train, test = load_target(spec, args.data)
    if len(test) == 0 or len(train) == 0:
        raise SystemExit("数据为空，检查字段映射")
    train = cap_train(train, TRAIN_LIMIT)

    results = {}
    t0 = time.time()

    if args.stage in ("s0", "all"):
        results["s0"] = run_s0(spec, train, test)
    if args.stage in ("s1", "all"):
        s0_f1 = results["s0"]["macro_f1"] if "s0" in results else None
        m_a, m_b = run_s1(spec, train, test, s0_f1)
        results["s1a"], results["s1b"] = m_a, m_b
    if args.stage in ("s2", "all"):
        results["s2"] = run_s2(spec, train, test)

    summarize(spec, results)
    print(f"\n  总耗时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
