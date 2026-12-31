# -*- coding: utf-8 -*-
"""
step3_embed_lr.py — 第 3 步：冻结句向量 + 逻辑回归（基线B）

===========================================================
和第 2 步的唯一区别，是"把文本变成数字"这一段换了：

  第 2 步 TF-IDF：数词出现了没有 → 一个几万维的稀疏向量，词与词之间毫无关系
  第 3 步 句向量：用预训练模型读整句话 → 一个 384 维的稠密向量，
                  语义相近的文本，向量也相近

"冻结"的意思是：**预训练模型的参数一个都不改**，只把它输出的向量
拿去训一个逻辑回归。所以这一步不需要 GPU 也能跑，只是慢一些。

为什么要做这一步？
  它是"强基线"。如果它明显高于 TF-IDF，就说明"预训练表示比词袋更懂语义"——
  这正是报告里"传统基线与预训练模型的差异及原因"那一段要回答的。

同时做一个消融：拼接时加不加 [Q] / [A] 标记。
  加： [Q] 问题文本 [A] 回答文本   ← 告诉模型"这两段分别是什么角色"
  不加：问题文本 回答文本

运行：
    python src/step3_embed_lr.py
===========================================================

环境变量（可选）：
    EMB_MODEL   换模型，例如 BAAI/bge-small-en-v1.5
    HF_ENDPOINT 国内建议设成 https://hf-mirror.com
"""

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import (CACHE_DIR, FIGURE_DIR, RESULT_DIR, Timer, banner,
                    load_all, plot_confusion, print_report,
                    print_summary_table, save_metrics, save_predictions)

SEED = 42
MODEL_NAME = os.environ.get("EMB_MODEL", "intfloat/e5-small-v2")
MAX_SEQ_LEN = 512
BATCH_SIZE = 32

# 模型已在本机缓存时完全离线运行，避免联网检查更新时超时崩掉。
# 换新模型时设 HF_OFFLINE=0 恢复联网下载。
_hf_cache = os.path.join(
    os.environ.get("HF_HOME",
                   os.path.join(os.path.expanduser("~"), ".cache", "huggingface")),
    "hub")
_model_dir = os.path.join(_hf_cache, "models--" + MODEL_NAME.replace("/", "--"))
if os.environ.get("HF_OFFLINE", "1") != "0" and os.path.isdir(_model_dir):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


# ============================================================
# 文本拼接
# ============================================================

def build_texts(df: pd.DataFrame, mode: str) -> list[str]:
    """
    mode = "prefix" : [Q] 问题 [A] 回答     （主模型）
    mode = "plain"  : 问题 回答             （消融用）
    """
    if mode == "prefix":
        return (df["text_a"].map(lambda s: f"[Q] {s}") + " "
                + df["text_b"].map(lambda s: f"[A] {s}")).tolist()
    elif mode == "plain":
        return (df["text_a"] + " " + df["text_b"]).tolist()
    raise ValueError(f"未知的 mode: {mode}")


# ============================================================
# 编码（带缓存，第二次跑直接读 npy）
# ============================================================

def _slug(s: str) -> str:
    return s.replace("/", "_").replace("\\", "_").replace(":", "_")


def encode_split(model, df: pd.DataFrame, mode: str, split: str,
                 force: bool = False) -> np.ndarray:
    """把一批文本编码成向量，结果缓存在 cache/ 下。"""
    path = CACHE_DIR / f"emb_{_slug(MODEL_NAME)}_{mode}_{split}.npy"

    if path.exists() and not force:
        arr = np.load(path)
        if arr.shape[0] == len(df):
            print(f"    [{split}/{mode}] 读缓存 {arr.shape}")
            return arr
        print(f"    [{split}/{mode}] 缓存行数不符，重新编码")

    texts = build_texts(df, mode)
    t0 = time.time()
    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # 归一化后，向量点积就等于余弦相似度
    )
    dt = time.time() - t0
    np.save(path, emb)
    print(f"    [{split}/{mode}] 编码完成 {emb.shape}，"
          f"{dt:.1f} 秒（{len(texts) / dt:.0f} 条/秒）→ {path.name}")
    return emb


# ============================================================
# 主流程
# ============================================================

def run_one(train, test, model, mode: str, tag: str):
    banner(f"句向量编码（{tag}）")

    E_train = encode_split(model, train, mode, "train")
    E_test = encode_split(model, test, mode, "test")

    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()

    print("\n  训练逻辑回归 …")
    with Timer() as t:
        clf = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",   # 和第 2 步保持一致，才是公平比较
            random_state=SEED,
        )
        clf.fit(E_train, y_train)
    y_pred = clf.predict(E_test)
    proba = clf.predict_proba(E_test)

    model_tag = f"e5_{tag}"
    m = print_report(y_test, y_pred, f"{MODEL_NAME}（{tag}）+ LR")
    m["runtime_sec"] = round(t.sec, 1)
    m["config"] = {
        "encoder": MODEL_NAME,
        "embed_dim": int(E_train.shape[1]),
        "max_seq_len": MAX_SEQ_LEN,
        "text_mode": mode,
        "classifier": "LogisticRegression(max_iter=3000, class_weight=balanced)",
        "seed": SEED,
    }

    save_predictions(model_tag, test["id"].tolist(), y_test, y_pred, proba)
    save_metrics(model_tag, m)
    return m


def main():
    # ---------- 检查环境 ----------
    import torch
    from sentence_transformers import SentenceTransformer

    banner("环境检查")
    cuda = torch.cuda.is_available()
    print(f"  torch {torch.__version__}")
    print(f"  CUDA 可用 {cuda}" + (f"，设备 {torch.cuda.get_device_name(0)}" if cuda else
                                 "  ← 会用 CPU，速度慢但不影响结果"))
    torch.manual_seed(SEED)

    # ---------- 加载编码器 ----------
    banner(f"加载编码器 {MODEL_NAME}")
    if os.environ.get("HF_ENDPOINT"):
        print(f"  HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")
    device = "cuda" if cuda else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_SEQ_LEN
    print(f"  向量维度 {model.get_sentence_embedding_dimension()}")
    print(f"  最大长度 {MODEL_NAME} 支持 {model.max_seq_length} 个子词")

    # ---------- 读数据 ----------
    train, test = load_all()

    # 提醒：回答平均近 300 词，512 的子词上限会截断一部分长回答
    over = int((train["len_b"] > 380).sum())
    print(f"\n  提示：训练集中有 {over} 条回答超过 380 词"
          f"（{over / len(train) * 100:.1f}%），编码时可能被截断。")
    print("       这不是 bug，但要在报告的局限性里提一句。")

    # ---------- 主模型：带 [Q]/[A] 前缀 ----------
    m_prefix = run_one(train, test, model, "prefix", "prefix")

    # ---------- 消融：不带前缀 ----------
    m_plain = run_one(train, test, model, "plain", "plain")

    # ---------- 消融结论 ----------
    banner("消融：[Q] / [A] 前缀有没有用")
    d = m_prefix["macro_f1"] - m_plain["macro_f1"]
    print(f"  无前缀（纯拼接）  Macro-F1 = {m_plain['macro_f1']:.4f}")
    print(f"  带 [Q]/[A] 前缀   Macro-F1 = {m_prefix['macro_f1']:.4f}")
    print(f"  差值 {d:+.4f}（{'前缀有帮助' if d > 0.005 else '前缀没有明显帮助'}）")

    print("\n  逐类变化（带前缀 - 无前缀）：")
    for name in m_prefix["per_class"]:
        a = m_plain["per_class"][name]["f1"]
        b = m_prefix["per_class"][name]["f1"]
        print(f"    {name:<18} {a:.4f} → {b:.4f}  ({b - a:+.4f})")

    # ---------- 画混淆矩阵 ----------
    best = m_prefix if m_prefix["macro_f1"] >= m_plain["macro_f1"] else m_plain
    tag = "带前缀" if best is m_prefix else "无前缀"
    plot_confusion(best["confusion_matrix"], f"混淆矩阵 — 冻结 E5-small（{tag}）+ LR",
                   FIGURE_DIR / "confusion_embed.png")

    # ---------- 和前面的模型对比 ----------
    banner("和前面的模型对比")
    try:
        s = pd.read_csv(RESULT_DIR / "summary.csv")
        print(f"  {'模型':<28}{'Acc':>8}{'Macro-F1':>11}")
        for _, r in s.iterrows():
            name = r["display"] if "display" in s.columns else r["model"]
            print(f"  {name:<28}{r['accuracy']:>8.4f}{r['macro_f1']:>11.4f}")

        base = s[s["model"] == "majority"]
        tfidf = s[s["model"] == "tfidf_uni_bigram"]
        if len(base) and len(tfidf):
            b = base.iloc[0]
            t = tfidf.iloc[0]
            print(f"\n  相对多数类地板：Macro-F1 {best['macro_f1'] - b['macro_f1']:+.4f}")
            print(f"  相对 TF-IDF 最佳：Macro-F1 {best['macro_f1'] - t['macro_f1']:+.4f}"
                  f"  ← 这就是'预训练表示比词袋强多少'的答案")
    except FileNotFoundError:
        print("  没找到 summary.csv，先跑 step1 / step2 会更完整")

    # ---------- 结论 ----------
    banner("这一步说明了什么")
    delta = best["macro_f1"] - m_plain["macro_f1"]
    if delta > 0.005:
        prefix_note = ("说明明确的段落标记帮助模型区分「问题」和「回答」，"
                       "这是一个可以写进报告的消融结论。")
    else:
        prefix_note = ("说明在这个模型上，前缀不是关键因素——"
                       "负结果同样值得写，它能反驳「加标记总有用」的想当然。")

    # 和 TF-IDF 最佳成绩逐类对比（这是本步最有信息量的一段）
    cmp_lines = []
    cmp_head = ""
    try:
        s = pd.read_csv(RESULT_DIR / "summary.csv")
        t = s[s["model"] == "tfidf_uni_bigram"]
        if len(t):
            t = t.iloc[0]
            pairs = [
                ("Clear Reply", t["f1_clear"]),
                ("Ambivalent", t["f1_ambivalent"]),
                ("Clear Non-Reply", t["f1_nonreply"]),
            ]
            for name, old in pairs:
                new = best["per_class"][name]["f1"]
                cmp_lines.append(f"      {name:<18}{old:.4f} → {new:.4f}  ({new - old:+.4f})")
            cmp_head = (f"\n      TF-IDF 最佳 {t['macro_f1']:.4f} → 句向量 {best['macro_f1']:.4f}"
                        f"（{best['macro_f1'] - t['macro_f1']:+.4f}）")
    except (FileNotFoundError, KeyError):
        cmp_head = ""

    print(f"""
  1. 冻结句向量把 Macro-F1 提到 {best['macro_f1']:.4f}。{cmp_head}
     逐类看（这才是有信息量的部分）：
""" + ("\n".join(cmp_lines) if cmp_lines else "      （先跑 step2 才有对比）") + f"""

     读法：句向量的收益集中在需要「读懂」的两类（Clear Reply、Ambivalent），
     因为它们的区别在语义，不在字面。而 Clear Non-Reply 反而可能退步——
     它靠「短长度 + 固定套话」就能被词袋抓住，换成语义表示反倒丢掉了这条线索。
     这条观察可以直接写进报告的「预训练模型的提升主要来自哪个类别」。

  2. 带不带 [Q]/[A] 前缀的差值是 {delta:+.4f}。
     {prefix_note}

  3. 这一步仍然是「冻结」的：编码器参数一个没改，只是借用了它已有的表示能力。
     下一步微调，才是让模型真正学这个任务。
""")

    print_summary_table()
    print("\n下一步：python src/step4_finetune.py（需要 8GB 显存，跑 DeBERTa 句对微调）\n")


if __name__ == "__main__":
    main()
