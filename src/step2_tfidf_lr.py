# -*- coding: utf-8 -*-
"""
step2_tfidf_lr.py — 第 2 步：TF-IDF + 逻辑回归（基线A，必做）

===========================================================
这是模板要求的"传统基线"。整件事分两段：

  ① 把文本变成数字（TF-IDF）
     每一段文本 → 一个很长的向量，每个位置对应一个词，
     值表示"这个词对区分类别有多重要"。

  ② 在数字上画一条分界线（逻辑回归）
     给每个词学一个权重，加权求和 → 得到属于每一类的概率。
     好处：权重是能看懂的 —— 跑完会打印每个类最"有代表性"的词。

为什么要两档 unigram / unigram+bigram？
  unigram  只看单个词（"refuse"）
  bigram   还看相邻两词（"not going"）
  比较一下就知道"词序"有没有带来收益，这是报告里能写的一段分析。

运行：
    python src/step2_tfidf_lr.py
===========================================================
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (FIGURE_DIR, LABELS, RESULT_DIR, Timer, banner, save_metrics,
                    save_predictions, load_all, plot_confusion, print_report,
                    print_summary_table)

SEED = 42
SEP = " [SEP] "  # 明确的分隔符：让模型知道"这里是问题的结尾"


def build_input(df: pd.DataFrame) -> list[str]:
    """问句和回答拼成一段文本，中间用 SEP 隔开。"""
    return (df["text_a"] + SEP + df["text_b"]).tolist()


def make_pipeline(ngram: tuple, max_features: int = 30000, balanced: bool = True):
    """搭一条流水线：TF-IDF → 逻辑回归。"""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram,
                    max_features=max_features,
                    sublinear_tf=True,     # 用 1+log(tf) 代替 tf，抑制长文本
                    min_df=2,              # 只出现 1 次的词丢掉，太噪声
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced" if balanced else None,
                    random_state=SEED,
                ),
            ),
        ]
    )


def show_top_features(pipe: Pipeline, k: int = 12) -> None:
    """
    打印每个类别权重最高的词。
    这一段直接回答报告里"TF-IDF 可能依赖哪些表面词汇"那个问题。
    """
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())

    print("\n【每个类别权重最高的词】(这些词会把样本推向该类)")
    for i, label in enumerate(LABELS):
        top = np.argsort(clf.coef_[i])[-k:][::-1]
        words = ", ".join(names[top])
        print(f"  {label:<18} {words}")

    print("\n【怎么读这张表】")
    print("  Clear Non-Reply 那一行如果出现 don't know / no comment /")
    print("  didn't hear the question 这类固定套话，说明词袋其实是在")
    print("  认'拒绝的句式模板'，而不是真的比较了问题和回答的语义。")
    print("  这条观察可以直接写进报告的错误分析。")


def run_one(train, test, ngram, tag: str):
    """跑一档配置，返回 (metrics, pipeline)。"""
    banner(f"TF-IDF {tag} + 逻辑回归")

    X_train = build_input(train)
    X_test = build_input(test)
    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()

    pipe = make_pipeline(ngram)
    with Timer() as t:
        pipe.fit(X_train, y_train)

    n_feat = len(pipe.named_steps["tfidf"].get_feature_names_out())
    print(f"  词表维度 {n_feat}")

    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)

    model_name = f"tfidf_{tag}"
    m = print_report(y_test, y_pred, f"TF-IDF {tag} + LR")
    m["vocab_size"] = int(n_feat)
    m["runtime_sec"] = round(t.sec, 1)
    m["config"] = {"ngram_range": list(ngram), "max_features": 30000,
                   "sublinear_tf": True, "min_df": 2,
                   "class_weight": "balanced", "max_iter": 2000, "seed": SEED}

    save_predictions(model_name, test["id"].tolist(), y_test, y_pred, proba)
    save_metrics(model_name, m)
    return m, pipe


def main():
    train, test = load_all()

    # ---------- 两档配置 ----------
    m_uni, pipe_uni = run_one(train, test, (1, 1), "unigram")
    m_bi, pipe_bi = run_one(train, test, (1, 2), "uni_bigram")

    # ---------- 可解释性：看看模型到底在靠什么词 ----------
    show_top_features(pipe_uni)

    # ---------- 消融对比 ----------
    banner("消融：加不加 bigram")
    d = m_bi["macro_f1"] - m_uni["macro_f1"]
    print(f"  unigram          Macro-F1 = {m_uni['macro_f1']:.4f}")
    print(f"  unigram+bigram   Macro-F1 = {m_bi['macro_f1']:.4f}")
    print(f"  差值 {d:+.4f}（{'bigram 有收益' if d > 0.005 else 'bigram 收益有限'}）")

    # ---------- 画表现较好那一档的混淆矩阵 ----------
    best = m_bi if m_bi["macro_f1"] >= m_uni["macro_f1"] else m_uni
    tag = "uni_bigram" if best is m_bi else "unigram"
    plot_confusion(best["confusion_matrix"], f"混淆矩阵 — TF-IDF {tag} + LR",
                   FIGURE_DIR / "confusion_tfidf.png")

    # ---------- 和地板比 ----------
    banner("和多数类地板对比")
    try:
        base = pd.read_csv(RESULT_DIR / "summary.csv")
        base_row = base[base["model"] == "majority"]
        if len(base_row):
            b = base_row.iloc[0]
            print(f"  多数类基线   Acc={b['accuracy']:.4f}  Macro-F1={b['macro_f1']:.4f}")
            print(f"  TF-IDF 最佳  Acc={best['accuracy']:.4f}  Macro-F1={best['macro_f1']:.4f}")
            print(f"  提升         Acc {best['accuracy'] - b['accuracy']:+.4f}"
                  f"  Macro-F1 {best['macro_f1'] - b['macro_f1']:+.4f}")
    except FileNotFoundError:
        print("  没找到多数类基线的结果，先跑 step1_majority.py 会更完整")

    print_summary_table()
    print("\n【接下来该看什么】")
    print("  1. 哪一类的 F1 最低？看上面逐类那两行。")
    print("  2. 混淆矩阵里最大的两个非对角数字是多少？那就是主要误差方向。")
    print("  3. 这两个答案写进报告的'（六）实验过程及内容'。\n")


if __name__ == "__main__":
    main()
