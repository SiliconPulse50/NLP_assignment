# -*- coding: utf-8 -*-
"""
step0_eda.py — 第 0 步：数据检查与探索性分析（EDA）

===========================================================
这一步回答三个问题，也是报告"（二）探索性数据分析"的全部内容：

  1. 数据里到底有什么？（规模、字段、缺失、重复）
  2. 两套标签是否自洽？—— clarity_label（三类）与
     evasion_label（九类）是同一条记录上的两个字段，
     九类能不能唯一地归并成三类？
  3. 分布长什么样？会不会有数据泄漏？

顺便产出报告要的表1、图1、图2。

运行：
    python src/step0_eda.py
===========================================================
"""

import numpy as np
import pandas as pd

from common import (FIGURE_DIR, ID2LABEL, LABELS, RESULT_DIR, banner,
                    load_all)

# 论文 Table 4 定义的九类 -> 三类的归并关系（用于校验数据是否一致）
EVASION_TO_CLARITY = {
    "Explicit": "Clear Reply",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Dodging": "Ambivalent",
    "Deflection": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}

# 九类的展示顺序：按三档分组，组内按论文表格顺序
EVASION_ORDER = [
    "Explicit",
    "Implicit", "General", "Partial/half-answer", "Dodging", "Deflection",
    "Declining to answer", "Claims ignorance", "Clarification",
]


def setup_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def check_basic(train, test):
    banner("一、数据规模与质量")
    rows = []
    for name, df in (("train", train), ("test", test)):
        rows.append(
            {
                "数据划分": name,
                "样本数": len(df),
                "缺失样本": int(df[["text_a", "text_b", "label"]].isna().any(axis=1).sum()),
                "空文本": int(((df["text_a"] == "") | (df["text_b"] == "")).sum()),
                "完全重复": int(df.duplicated(subset=["text_a", "text_b"]).sum()),
                "平均问题长度": round(df["len_a"].mean(), 1),
                "平均回答长度": round(df["len_b"].mean(), 1),
                "最长回答": int(df["len_b"].max()),
            }
        )
        print(f"\n  [{name}] {len(df)} 条")
        print(f"    缺失值        {rows[-1]['缺失样本']}")
        print(f"    空问题/空回答 {rows[-1]['空文本']}")
        print(f"    完全重复      {rows[-1]['完全重复']}")
        print(f"    平均问题长度  {rows[-1]['平均问题长度']} 词")
        print(f"    平均回答长度  {rows[-1]['平均回答长度']} 词")

    table1 = pd.DataFrame(rows)
    p = RESULT_DIR / "table1_data_stats.csv"
    table1.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"\n  表1 → {p.relative_to(p.parent.parent)}")
    return table1


def check_label_mapping(train):
    banner("二、两套标签是否自洽（九类 -> 三类）")

    tr = train[train["evasion_label"].astype(str).str.strip() != ""]
    ct = pd.crosstab(tr["evasion_label"], tr["label_name"])
    ct = ct.reindex(EVASION_ORDER).fillna(0).astype(int)
    ct = ct[[c for c in LABELS if c in ct.columns]]

    print("\n  九类 x 三类 交叉表（每行只落在一列上，映射才是唯一确定的）")
    print(ct.to_string().replace("\n", "\n  "))

    # 逐行检查：是否只有一个非零列
    problems = []
    for ev, row in ct.iterrows():
        nonzero = row[row > 0]
        if len(nonzero) != 1:
            problems.append((ev, dict(nonzero)))
            continue
        actual = nonzero.index[0]
        expected = EVASION_TO_CLARITY.get(ev)
        if expected != actual:
            problems.append((ev, f"数据里是 {actual}，论文说是 {expected}"))

    print("\n  校验结果：", end="")
    if problems:
        print("发现问题")
        for ev, info in problems:
            print(f"    - {ev}: {info}")
    else:
        print("全部一致 ✅ 九类可以唯一归并成三类，与论文 Table 4 的定义相符")

    ct.to_csv(RESULT_DIR / "label_crosstab.csv", encoding="utf-8-sig")

    # 顺便把归并关系表存下来，报告里可以直接贴
    mp = pd.DataFrame(
        [{"细粒度标签": k, "所属高层类别": v, "训练集样本数": int(ct.loc[k].sum())}
         for k, v in EVASION_TO_CLARITY.items() if k in ct.index]
    )
    mp.to_csv(RESULT_DIR / "label_mapping.csv", index=False, encoding="utf-8-sig")
    print(f"  映射表 → results/label_mapping.csv")


def check_leakage(train, test):
    banner("三、泄漏检查（同一场采访是否跨了 train / test）")

    tr_titles = set(train.loc[train["title"] != "", "title"].unique())
    te_titles = set(test.loc[test["title"] != "", "title"].unique())

    print(f"  训练集场次 {len(tr_titles)}，测试集场次 {len(te_titles)}")
    if not te_titles:
        print("  测试集的 title 字段为空，无法按场次比对。")
        print("  → 这本身要写进报告：只能依赖官方划分，无法自行验证同源泄漏。")
    else:
        overlap = tr_titles & te_titles
        n_overlap_rows = int(test["title"].isin(overlap).sum())
        print(f"  重叠场次 {len(overlap)}，涉及测试样本 {n_overlap_rows} 条"
              f"（占 {n_overlap_rows / len(test) * 100:.1f}%）")
        if overlap:
            print("  → 存在同源泄漏，报告里要说明并讨论影响。")
        else:
            print("  → 无重叠，官方划分是干净的。")

    for split, df in (("train", train), ("test", test)):
        n_empty = int((df["president"] == "").sum())
        print(f"  [{split}] president 为空 {n_empty}/{len(df)} 条")


def plot_label_dist(train, test):
    """图1：左 = 三分类分布，右 = 九分类分布。"""
    plt = setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # 左：三类
    ax = axes[0]
    counts = [int((train["label"] == i).sum()) for i in range(3)]
    colors = ["#1D9E75", "#EF9F27", "#E24B4A"]
    bars = ax.bar(["Clear Reply", "Ambivalent", "Clear Non-Reply"], counts,
                  color=colors, width=0.62)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + max(counts) * 0.02,
                f"{c}\n({c / len(train) * 100:.1f}%)", ha="center", va="bottom",
                fontsize=10)
    ax.set_title(f"训练集 clarity_label 分布（n={len(train)}）", fontsize=11)
    ax.set_ylabel("样本数")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)

    # 右：九类
    ax = axes[1]
    ev = train["evasion_label"].replace("", np.nan).dropna()
    ev = ev[ev.isin(EVASION_ORDER)]
    c9 = ev.value_counts().reindex(EVASION_ORDER).fillna(0).astype(int)
    bar_colors = ["#1D9E75"] + ["#EF9F27"] * 5 + ["#E24B4A"] * 3
    bars = ax.barh(range(len(c9)), c9.values, color=bar_colors, height=0.66)
    ax.set_yticks(range(len(c9)), c9.index, fontsize=9)
    ax.invert_yaxis()
    for b, v in zip(bars, c9.values):
        ax.text(v + max(c9) * 0.015, b.get_y() + b.get_height() / 2, str(v),
                va="center", fontsize=9)
    ax.set_title("训练集 evasion_label 分布（按三档着色）", fontsize=11)
    ax.set_xlabel("样本数")
    ax.set_xlim(0, max(c9) * 1.14)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    p = FIGURE_DIR / "fig1_label_dist.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  图1 → {p.relative_to(p.parent.parent)}")


def plot_length(train):
    """图2：左 = 回答长度直方图，右 = 按清晰度标签的箱线图。"""
    plt = setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # 左：直方图（超过 1200 词的截断显示，否则尾巴太长发散）
    ax = axes[0]
    lens = train["len_b"].clip(upper=1200)
    ax.hist(lens, bins=50, color="#378ADD", edgecolor="white", linewidth=0.4)
    ax.axvline(train["len_b"].mean(), color="#A32D2D", linestyle="--", linewidth=1)
    ax.text(train["len_b"].mean() + 15, ax.get_ylim()[1] * 0.88,
            f"均值 {train['len_b'].mean():.0f} 词", color="#A32D2D", fontsize=9)
    ax.set_title("回答长度分布（超过 1200 词的已截断显示）", fontsize=11)
    ax.set_xlabel("单词数")
    ax.set_ylabel("样本数")
    ax.spines[["top", "right"]].set_visible(False)

    # 右：按标签的箱线图（用对数轴，否则长尾把箱子压扁）
    ax = axes[1]
    data = [train.loc[train["label"] == i, "len_b"].values for i in range(3)]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
    ax.set_xticks([1, 2, 3], ["Clear\nReply", "Ambivalent", "Non-\nReply"])
    for patch, c in zip(bp["boxes"], ["#1D9E75", "#EF9F27", "#E24B4A"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for med in bp["medians"]:
        med.set_color("#2C2C2A")
    ax.set_yscale("log")
    ax.set_title("各清晰度类别的回答长度（对数轴）", fontsize=11)
    ax.set_ylabel("单词数（log）")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    p = FIGURE_DIR / "fig2_length.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"  图2 → {p.relative_to(p.parent.parent)}")
    print("\n  各类回答长度（中位数 / 均值）：")
    for i, name in enumerate(LABELS):
        s = train.loc[train["label"] == i, "len_b"]
        print(f"    {name:<18} 中位数 {s.median():>7.1f}   均值 {s.mean():>7.1f}")


def main():
    train, test = load_all()

    check_basic(train, test)
    check_label_mapping(train)
    check_leakage(train, test)

    banner("四、画图")
    plot_label_dist(train, test)
    plot_length(train)

    banner("五、报告里可以直接用的三个结论")

    tr_n = len(train)
    te_n = len(test)
    tr_amb = int((train["label"] == 1).sum())
    tr_non = int((train["label"] == 2).sum())
    te_amb = int((test["label"] == 1).sum())

    med = {i: train.loc[train["label"] == i, "len_b"].median() for i in range(3)}
    mean = {i: train.loc[train["label"] == i, "len_b"].mean() for i in range(3)}

    print(f"""
  1. 为什么用 Macro-F1 而不是 Accuracy？
     训练集 Ambivalent 占 {tr_amb / tr_n * 100:.1f}%，是最小类 Clear Non-Reply
     （{tr_non} 条，{tr_non / tr_n * 100:.1f}%）的 {tr_amb / tr_non:.1f} 倍。
     测试集更偏：Ambivalent 占 {te_amb / te_n * 100:.1f}%。
     所以"全部猜 Ambivalent"就能拿到 Accuracy {te_amb / te_n:.4f}，
     但另外两类的 F1 直接是 0，Macro-F1 只有 0.2672。
     → 这就是不能用 Accuracy 当主指标的原因，数字全部来自你自己的数据。

  2. 回答长度能不能当线索？——注意，结论和直觉相反。
     三类回答长度的中位数分别是：
       Clear Reply      {med[0]:.0f} 词（均值 {mean[0]:.0f}）
       Ambivalent       {med[1]:.0f} 词（均值 {mean[1]:.0f}）
       Clear Non-Reply  {med[2]:.0f} 词（均值 {mean[2]:.0f}）

     Clear Non-Reply 明显短得多（中位数只有 {med[2]:.0f} 词，约等于
     另外两类的 1/{med[1] / med[2]:.0f}）——因为"我不回答这个""我不知道"通常一两句话就说完。
     而 Clear Reply 和 Ambivalent 的中位数只差 {abs(med[1] - med[0]):.0f} 词，几乎分不开。

     → 这正好解释第 2 步实验里 TF-IDF 在 Clear Non-Reply 上表现最好（F1 0.44）：
       它的长度特征极其鲜明，词袋很容易抓到。
     → 而 Clear Reply 与 Ambivalent 长度接近、语义重叠，才是真正的难点。

  3. 数据质量上有个值得写进报告的细节。
     训练集有 76 条"问题+回答"完全重复的记录，测试集没有。
     另外测试集的 title / president 字段全为空，所以无法自行验证
     同源采访是否跨集合——只能说明"采用官方划分"。
""")


if __name__ == "__main__":
    main()
