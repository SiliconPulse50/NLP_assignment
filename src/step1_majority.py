# -*- coding: utf-8 -*-
"""
step1_majority.py — 第 1 步：多数类基线（Majority-class Baseline）

===========================================================
这一步不训练任何模型。它只做一件事：
    把测试集里所有样本，全部猜成训练集里最多的那一类。

听起来很傻，但它有两个不可替代的作用：

  1. 它是"地板"。后面 TF-IDF、预训练模型算出来的 0.47、0.55，
     到底算好还是算差？跟这个地板比才知道。
  2. 它是"为什么必须用 Macro-F1"的最硬证据。
     你会亲眼看到：Accuracy 0.67，Macro-F1 只有 0.27。

运行：
    python src/step1_majority.py
===========================================================
"""

import numpy as np
import pandas as pd

from common import (LABELS, RESULT_DIR, banner, evaluate, load_all,
                    plot_confusion, print_report, print_summary_table,
                    save_metrics, save_predictions, FIGURE_DIR)


def main():
    banner("第 1 步：多数类基线")

    # ---------- 读数据 ----------
    train, test = load_all()

    # ---------- 先认识数据 ----------
    print("\n【数据规模】")
    print(f"  训练集 {len(train)} 条   test {len(test)} 条")

    print("\n【训练集标签分布】")
    dist = train["label"].value_counts().sort_index()
    for i, name in enumerate(LABELS):
        n = int(dist.get(i, 0))
        print(f"  {name:<18}{n:>6} 条   {n / len(train) * 100:5.1f}%")

    print("\n【字段检查】")
    print(f"  空问题   {int((train['text_a'] == '').sum())} 条")
    print(f"  空回答   {int((train['text_b'] == '').sum())} 条")
    print(f"  问题平均长度 {train['len_a'].mean():.1f} 词")
    print(f"  回答平均长度 {train['len_b'].mean():.1f} 词"
          f"（最长 {int(train['len_b'].max())} 词）")

    # ---------- 多数类基线 ----------
    # 训练集里最多的类别 = 我们要"无脑猜"的那一类
    majority_label = int(train["label"].value_counts().idxmax())
    majority_name = LABELS[majority_label]

    banner(f"多数类基线：全部预测为 {majority_name}")

    y_true = test["label"].to_numpy()
    y_pred = np.full_like(y_true, majority_label)

    # 概率：把 1.0 全给这一类的意思；这里只是一个示意，基线没有真实概率
    proba = np.zeros((len(y_true), 3))
    proba[:, majority_label] = 1.0

    m = print_report(y_true, y_pred, f"多数类基线（全猜 {majority_name}）")
    # 存盘时用一个稳定的英文标识，方便后面被别的脚本引用
    m["display_name"] = m["model"]
    m["model"] = "majority"

    # ---------- 保存产物 ----------
    save_predictions("majority", test["id"].tolist(), y_true, y_pred, proba)
    save_metrics("majority", m)
    plot_confusion(m["confusion_matrix"], "混淆矩阵 — 多数类基线", 
                   FIGURE_DIR / "confusion_majority.png")

    # ---------- 把这一步的结论讲清楚 ----------
    banner("这一步说明了什么")

    acc = m["accuracy"]
    f1 = m["macro_f1"]

    print(f"""
  1. 这个模型"什么都没学"，只是把全部 {len(test)} 条都猜成 {majority_name}。
     它拿到了 Accuracy = {acc:.4f}。

  2. 但它的 Macro-F1 只有 {f1:.4f}。
     原因：另外两类的 F1 直接等于 0，平均下来被拉得很低。
     逐类看上面那张表 —— 有两行的 F1 是 0.0000。

  3. 所以：
     Accuracy {acc:.1%}  ≠  模型学会了 {acc:.1%} 的东西。
     它只是押中了样本最多的那一类。
     这就是"类别不平衡时 Accuracy 会骗人"的含义，也是本任务
     必须用 Macro-F1 作主指标的理由。

  4. 记住这两个数：地板 Acc={acc:.4f} / Macro-F1={f1:.4f}。
     报告里"表3 模型总体性能"的第一行就是它。
""")

    print_summary_table()
    print("下一步：python src/step2_tfidf_lr.py")
    print(f"（所有产物在 {RESULT_DIR.relative_to(RESULT_DIR.parent)}/ 下）\n")


if __name__ == "__main__":
    main()
