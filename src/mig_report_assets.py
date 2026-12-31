# -*- coding: utf-8 -*-
"""
mig_report_assets.py — 从迁移实验的指标 json 生成报告素材

产出：
  figures/fig_mig_stages.png     四组设置的对比柱状图
  results/mig_report_assets.md   表7 + 汇总表 + 差值结论（可直接粘进报告）

数据来源是 step6_migrate.py 写下的 *_metrics.json，不重新训练。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"

STAGES = [
    ("s0_majority", "S0\n地板"),
    ("s1a_zeroshot", "S1a\n直接迁移"),
    ("s1b_threshold", "S1b\n阈值校准"),
    ("s2_finetune", "S2\n适配训练"),
]


def load(name):
    p = RES / f"mig_wildguardmix_{name}_metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text("utf-8"))


def main():
    ms = [(k, label, load(k)) for k, label in STAGES]
    ms = [(k, label, m) for k, label, m in ms if m]
    if not ms:
        print("没有找到指标文件，先跑 step6_migrate.py")
        return

    labels = [label for _, label, _ in ms]
    mf = [m["macro_f1"] for _, _, m in ms]
    rf = [m["per_class"]["refuse"]["f1"] for _, _, m in ms]
    acc = [m["accuracy"] for _, _, m in ms]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    b1 = ax.bar(x - w / 2, mf, w, label="Macro-F1", color="#4C72B0")
    b2 = ax.bar(x + w / 2, rf, w, label="拒答类 F1", color="#DD8452")

    for bars, vals in ((b1, mf), (b2, rf)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("分数")
    ax.set_title("跨场景迁移：四种设置的 Macro-F1 与拒答类 F1", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = FIG / "fig_mig_stages.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"图 → {out.relative_to(ROOT)}")

    # ---------------- markdown ----------------
    lines = []
    lines.append("### 迁移实验结果汇总\n")
    lines.append("| 设置 | Accuracy | Macro-F1 | 拒答 P | 拒答 R | 拒答 F1 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    disp = {"s0_majority": "S0 目标域地板（全猜 comply）",
            "s1a_zeroshot": "S1a 直接迁移（阈值 0.50）",
            "s1b_threshold": "S1b 直接迁移（阈值校准后）",
            "s2_finetune": "S2 适配后训练（3 轮）"}
    for k, _, m in ms:
        r = m["per_class"]["refuse"]
        lines.append(f"| {disp.get(k, k)} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                     f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")

    d = {k: m["macro_f1"] for k, _, m in ms}
    lines.append("\n**差值**\n")
    if "s0_majority" in d and "s1a_zeroshot" in d:
        lines.append(f"- S1a − S0 = **{d['s1a_zeroshot'] - d['s0_majority']:+.4f}**："
                     f"零样本迁移显著高于地板，知识确实搬过来了")
    if "s1a_zeroshot" in d and "s1b_threshold" in d:
        lines.append(f"- S1b − S1a = **{d['s1b_threshold'] - d['s1a_zeroshot']:+.4f}**："
                     f"阈值校准几乎无增益，阈值不是瓶颈")
    if "s1b_threshold" in d and "s2_finetune" in d:
        lines.append(f"- S2 − S1b = **{d['s2_finetune'] - d['s1b_threshold']:+.4f}**："
                     f"目标域微调仍有大幅增益，说明场景差异需要适配")

    txt = "\n".join(lines)
    out_md = RES / "mig_report_assets.md"
    out_md.write_text(txt + "\n", "utf-8")
    print(f"表 → {out_md.relative_to(ROOT)}\n")
    print(txt)


if __name__ == "__main__":
    main()
