"""
第 5 步：错误分析（对应报告表5）

这一步不训练任何模型，只做三件事：
  1. 统计误判的方向分布（哪两类最容易混）
  2. 按回答长度分桶，看误差和长度有没有关系
  3. 从每个误判方向里分层抽取样本（长/中/短各一条），供人工阅读归类

输出的 candidates.md 是给你"读"的，不是给你"交"的。
表5 的最后一列（误差类型）必须由你自己判断后填写。

用法：
    .venv\\Scripts\\python src/step5_error_analysis.py
可选环境变量：
    ERR_MODEL   用哪个模型的预测（默认 ft_roberta_base_bal6，即最终模型）
    ERR_PER_DIR 每个误判方向抽几条（默认 3）
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE_DIR, FIGURE_DIR, LABELS, RESULT_DIR, banner,
                    load_all)

MODEL_TAG = os.environ.get("ERR_MODEL", "ft_roberta_base_bal6r")
PER_DIR = int(os.environ.get("ERR_PER_DIR", 3))
SHORT = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
ABBR = ["CR", "AMB", "CNR"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_pred() -> pd.DataFrame:
    p = RESULT_DIR / f"{MODEL_TAG}_predictions.csv"
    if not p.exists():
        raise SystemExit(f"找不到 {p}\n请先跑出该模型的预测文件。")
    return pd.read_csv(p)


def main():

    _, test = load_all()
    pred = load_pred()

    if "id" in test.columns and "id" in pred.columns:
        df = pred.merge(test, on="id", how="left", suffixes=("", "_raw"))
    else:
        raise SystemExit("数据里没有 id 列，无法对齐原文。")

    df["q"] = df["text_a"].astype(str)
    df["a"] = df["text_b"].astype(str)
    df["w_a"] = df["a"].str.split().str.len()
    df["w_q"] = df["q"].str.split().str.len()
    df["correct"] = df["gold"] == df["prediction"]
    df["dir"] = df.apply(
        lambda r: f"{ABBR[int(r['gold'])]}→{ABBR[int(r['prediction'])]}", axis=1)

    banner(f"模型 {MODEL_TAG}　共 {len(df)} 条，误判 {int((~df['correct']).sum())} 条")

    # ---------- 1. 误判方向统计 ----------
    banner("一、误判方向分布（哪两类最容易混）")
    wrong = df[~df["correct"]]
    dirs = wrong["dir"].value_counts()
    total_wrong = len(wrong)
    rows = []
    for d, n in dirs.items():
        rows.append({"方向": d, "条数": int(n), "占误判比例": round(n / total_wrong, 4)})
    stat = pd.DataFrame(rows)
    print(stat.to_string(index=False))
    stat.to_csv(RESULT_DIR / "error_direction.csv", index=False, encoding="utf-8-sig")

    print(f"\n  误判总数 {total_wrong} / {len(df)} = {total_wrong / len(df):.1%}")
    print(f"  其中 CR↔AMB 两个方向合计 "
          f"{int(dirs.get('CR→AMB', 0) + dirs.get('AMB→CR', 0))} 条，"
          f"占 {(dirs.get('CR→AMB', 0) + dirs.get('AMB→CR', 0)) / total_wrong:.1%}")

    # ---------- 2. 长度分桶 ----------
    banner("二、误差与回答长度的关系（分桶看准确率）")
    bins = [0, 50, 150, 300, 600, 10 ** 9]
    names = ["<50 词", "50-150", "150-300", "300-600", ">600"]
    df["bucket"] = pd.cut(df["w_a"], bins=bins, labels=names, right=False)
    bt = df.groupby("bucket", observed=True).agg(
        样本数=("correct", "size"),
        准确率=("correct", "mean"),
        平均长度=(("w_a"), "mean"),
    ).reset_index()
    bt["准确率"] = bt["准确率"].round(4)
    bt["平均长度"] = bt["平均长度"].round(1)
    print(bt.to_string(index=False))

    print("\n  各真实类别的长度（词数）：")
    ln = df.groupby("gold").agg(
        中位数=(("w_a"), "median"), 均值=(("w_a"), "mean"),
        最短=(("w_a"), "min"), 最长=(("w_a"), "max")).round(1)
    ln.index = [SHORT[i] for i in ln.index]
    print(ln.to_string())

    print("\n  只看误判样本，按方向分：")
    wl = wrong.groupby("dir")[("w_a")].agg(["size", "median", "mean"]).round(1)
    wl.columns = ["条数", "长度中位数", "长度均值"]
    print(wl.to_string())

    # ---------- 2b. 分层看长度：防止辛普森悖论 ----------
    print("\n  ⚠ 但上表是混合了三个类别的。控制类别后，方向可能相反：")
    strat = {}
    for lab in (0, 1):
        sub = df[df["gold"] == lab].copy()
        if len(sub) < 9:
            continue
        sub["q3"] = pd.qcut(sub["w_a"], 3, labels=["短", "中", "长"],
                            duplicates="drop")
        g = sub.groupby("q3", observed=True).agg(
            条数=("correct", "size"), 准确率=("correct", "mean"),
            长度中位=("w_a", "median")).round(3)
        strat[SHORT[lab]] = g
        print(f"\n  {SHORT[lab]}（n={len(sub)}，按自身长度三分位切）")
        print(g.to_string())

    df["q3"] = pd.qcut(df["w_a"], 3, labels=["短", "中", "长"])
    overall = df.groupby("q3", observed=True).agg(
        条数=("correct", "size"), 准确率=("correct", "mean"),
        长度中位=("w_a", "median")).round(3)
    print("\n  整体（不分类）：")
    print(overall.to_string())
    pd.concat({k: v for k, v in strat.items()}, names=["类别"]).to_csv(
        RESULT_DIR / "error_length_stratified.csv", encoding="utf-8-sig")

    # 图4：整体趋势 vs 分层趋势（辛普森悖论可视化）
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    x = np.arange(len(overall))
    ax.plot(x, overall["准确率"], marker="o", lw=2.4, color="#2B2B2B",
            label="整体（不分类）")
    colors = {"Clear Reply": "#C44E52", "Ambivalent": "#4C72B0"}
    for name, g in strat.items():
        ax.plot(np.arange(len(g)), g["准确率"], marker="s", lw=1.8,
                color=colors.get(name), label=name)
        for i, v in enumerate(g["准确率"]):
            ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8.5,
                        color=colors.get(name))
    ax.set_xticks(x, overall.index, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("回答长度（每类内部按自身长度三分位切）", labelpad=6)
    ax.set_ylabel("准确率")
    ax.set_title("图4  长度与准确率：整体趋势与分类型趋势方向相反")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, frameon=False)
    fig.tight_layout()
    out = FIGURE_DIR / "fig4_length_bucket.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  图4 → {out}")

    # ---------- 3. 分层抽样，导出候选样本 ----------
    banner("三、候选误判样本（每个方向按长度长/中/短分层抽）")
    order = ["CR→AMB", "AMB→CR", "CNR→AMB", "AMB→CNR", "CR→CNR", "CNR→CR"]
    lines = [
        f"# 表5 候选误判样本（模型 {MODEL_TAG}）\n",
        "> 概率顺序：明确回答 Clear Reply / 含糊回避 Ambivalent / 拒绝回答 Clear Non-Reply\n",
        "> 用法：读下面每一条，判断它为什么会判错，把原因填进表5 最后一列。\n",
        "> **不要照抄这里的条数分配，也不要照抄我的措辞——原因必须你自己写。**\n",
    ]
    picked = []
    for d in order:
        sub = wrong[wrong["dir"] == d].sort_values(("w_a"))
        if not len(sub):
            continue
        if len(sub) <= PER_DIR:
            take = sub
        else:
            idx = np.linspace(0, len(sub) - 1, PER_DIR).round().astype(int)
            take = sub.iloc[sorted(set(idx))]
        lines.append(f"\n## 方向 {d}（共 {len(sub)} 条，下列 {len(take)} 条）\n")
        for _, r in take.iterrows():
            picked.append(r)
            prob = (f"{r.get('p_clear_reply', float('nan')):.3f} / "
                    f"{r.get('p_ambivalent', float('nan')):.3f} / "
                    f"{r.get('p_clear_nonreply', float('nan')):.3f}")
            ans = r["a"].replace("\n", " ")
            if len(ans) > 420:
                ans = ans[:420] + f"……（全文 {int(r['w_a'])} 词）"
            lines.append(
                f"**#{len(picked)}　{r['dir']}　回答 {int(r['w_a'])} 词　"
                f"概率 {prob}**\n\n"
                f"- 问题：{r['q'][:180]}\n"
                f"- 回答：{ans}\n"
                f"- 真实：{SHORT[int(r['gold'])]}　→　预测：{SHORT[int(r['prediction'])]}\n"
            )
    md = RESULT_DIR / "table5_candidates.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"  导出 {len(picked)} 条候选 → {md}")

    banner("四、接下来你要做的（不是代码能替代的）")
    print("""
  1. 打开 results/table5_candidates.md，逐条读。
  2. 给每条写一句"为什么会判错"，然后归纳成 3-4 类模式
     （例如：长而空泛 / 极短回答 / 明确表态被淹没 / 标签本身有歧义）。
  3. 从里面挑 10 条组表5，保证覆盖主要方向，且 3-4 类模式各有代表。
  4. 两条改进假设必须写成四段：
     现象 → 机制 → 干预 → 判据。

  判据一定要可量化，例如"CR→AMB 误判从 51 条降到 40 条以下，
  且 Macro-F1 不低于 0.5774"，而不是"效果会更好"。
""")


if __name__ == "__main__":
    main()
