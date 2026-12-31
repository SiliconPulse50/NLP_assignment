"""第 7 步：数据效率扩展实验（大作业三选一扩展之「数据效率」）。

问题：目标域（WildGuardMix）上，标注数据量 10% / 30% / 100% 对迁移后性能的影响。
做法：复用 step6_migrate.py 里已经写好的整套流水线——
       load_target（读数据+清洗）、cap_train（分层抽样）、split_dev（切 dev）、
       build_loader / infer（数据加载与推理）、以及 S2 的「源权重初始化 + 3 轮微调」训练循环。
      新写的只有「循环三个样本量 + 把训练评估那段参数化」这一小段。

运行：
    python src/step7_data_efficiency.py
环境变量（与 step6 一致）：
    DE_SEED=42   MIG_EPOCHS=3   MIG_BATCH=16   MIG_MAXLEN=384   MIG_LR=2e-5

产出：
    results/mig_wildguardmix_s2_eff_010 / _030 / _100 三个 metrics + predictions
    results/mig_wildguardmix_data_efficiency_summary.json
    figures/mig_wildguardmix_data_efficiency.png
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---- 直接复用 step6 的流水线函数（这是"代码可复用"的证据）----
from step6_migrate import (BATCH, DEV_FRAC, EPOCHS, LR, MAX_LEN, MODEL_DIR, SEED,
                           build_loader, cap_train, infer, load_target,
                           macro_f1_of, split_dev)

from common import (FIGURE_DIR, RESULT_DIR, ROOT, WILDGUARD_SPEC, banner,
                    get_spec, load_spec, plot_confusion_generic,
                    print_report_generic, save_metrics_generic,
                    save_predictions_generic)

# 三个样本量档位（相对全量 8000 的比例）
FRACTIONS = [0.10, 0.30, 1.00]
# 全量基准条数：与迁移实验 S2 一致，保证 100% 档复现 0.8743
FULL_N = int(os.environ.get("DE_FULL_N", 8000))


def train_and_eval(spec, sub_train: pd.DataFrame, test: pd.DataFrame, tag: str):
    """复用 step6 的 S2 训练循环，但把「训练 + 评估 + 存结果」参数化。

    sub_train 已经是分层抽样后、待切 dev 的训练集；tag 用于产物命名。
    返回 metrics dict。
    """
    torch = __import__("torch")
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub_tr, dev = split_dev(sub_train, DEV_FRAC, SEED)

    if MODEL_DIR.exists():
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR), num_labels=len(spec.labels),
            ignore_mismatched_sizes=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        model = AutoModelForSequenceClassification.from_pretrained(
            "roberta-base", num_labels=len(spec.labels))
    model.to(device)

    tr_loader = build_loader(sub_tr, tokenizer, MAX_LEN, shuffle=True)
    dev_loader = build_loader(dev, tokenizer, MAX_LEN)
    te_loader = build_loader(test, tokenizer, MAX_LEN)

    counts = sub_tr["label"].value_counts().sort_index().values
    weights = len(sub_tr) / (len(counts) * counts)
    w = torch.tensor(weights, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(len(tr_loader), 1) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best = {"macro_f1": -1.0, "epoch": 0}
    best_state = None
    curve = []
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for batch in tr_loader:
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
        dev_f1 = macro_f1_of(y_dev, proba_dev.argmax(axis=1), len(spec.labels))
        curve.append({"epoch": epoch,
                      "train_loss": round(running / max(len(tr_loader), 1), 4),
                      "dev_macro_f1": round(dev_f1, 4)})
        print(f"    epoch {epoch}  loss {running / max(len(tr_loader), 1):.4f}"
              f"  dev {dev_f1:.4f}")
        if dev_f1 > best["macro_f1"]:
            best = {"macro_f1": dev_f1, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    y_te, proba = infer(model, te_loader, device)
    pred = proba.argmax(axis=1)
    m = print_report_generic(y_te, pred, spec, f"S2 数据效率 {tag}")
    m["stage"] = f"eff_{tag}"
    m["train_size"] = int(len(sub_train))
    m["dev_size"] = int(len(dev))
    m["train_frac"] = tag
    m["best_epoch"] = best["epoch"]
    m["dev_macro_f1"] = round(best["macro_f1"], 4)
    m["train_curve"] = curve
    m["init_from"] = MODEL_DIR.name if MODEL_DIR.exists() else "roberta-base"
    m["config"] = {"epochs": EPOCHS, "lr": LR, "batch": BATCH, "max_len": MAX_LEN,
                   "class_weight": "balanced", "seed": SEED, "full_n": FULL_N}
    m["runtime_sec"] = round(time.time() - t0, 1)

    save_metrics_generic(f"mig_{spec.name}_s2_eff_{tag}", m)
    save_predictions_generic(f"mig_{spec.name}_s2_eff_{tag}",
                             test["id"].tolist(), y_te, pred, proba, spec)
    return m


def plot_curve(rows, spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    xs = [r["train_size"] for r in rows]
    ys = [r["macro_f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(xs, ys, marker="o", linewidth=1.6)
    for x, y, r in zip(xs, ys, rows):
        ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xlabel("目标域训练样本数")
    ax.set_ylabel("Macro-F1")
    ax.set_title("数据效率：标注数据量对迁移后性能的影响", fontsize=12)
    ax.set_xscale("log")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURE_DIR / f"mig_{spec.name}_data_efficiency.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  数据效率曲线 → {out.relative_to(ROOT)}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "wildguardmix.json"))
    ap.add_argument("--fractions", default=None,
                    help="逗号分隔，如 0.1,0.3,1.0；默认 0.10/0.30/1.00")
    args = ap.parse_args()

    spec = load_spec(args.config)
    fracs = ([float(x) for x in args.fractions.split(",")]
             if args.fractions else FRACTIONS)

    banner("数据效率扩展实验（目标域标注量 10% / 30% / 100%）")
    print(f"  数据集 {spec.name}　全量基准 {FULL_N} 条　轮数 {EPOCHS}　种子 {SEED}")

    train, test = load_target(spec, "real")

    rows = []
    t_all = time.time()
    for frac in fracs:
        n = int(round(FULL_N * frac))
        tag = f"{int(round(frac * 100)):03d}"
        sub = cap_train(train, n, SEED)
        print(f"\n  ==== 档位 {frac:.0%}（{len(sub)} 条）====")
        m = train_and_eval(spec, sub, test, tag)
        rows.append({"frac": frac, "train_size": int(len(sub)),
                     "macro_f1": round(m["macro_f1"], 4),
                     "accuracy": round(m["accuracy"], 4),
                     "refuse_f1": m["per_class"]["refuse"]["f1"]})

    print("\n" + "=" * 62)
    print(f"  {'标注量':<16}{'样本数':>8}{'Macro-F1':>12}{'Accuracy':>11}{'拒答F1':>10}")
    for r in rows:
        print(f"  {r['frac']:<15.0%}{r['train_size']:>8}{r['macro_f1']:>12.4f}"
              f"{r['accuracy']:>11.4f}{r['refuse_f1']:>10.4f}")

    summary = RESULT_DIR / f"mig_{spec.name}_data_efficiency_summary.json"
    summary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n  汇总 → {summary.relative_to(ROOT)}")
    plot_curve(rows, spec)
    print(f"  总耗时 {(time.time() - t_all) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
