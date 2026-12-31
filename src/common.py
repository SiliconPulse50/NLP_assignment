# -*- coding: utf-8 -*-
"""
common.py — 公共模块

这个文件承担三件事，后面所有实验脚本都复用它，保证
"同一套数据划分 + 同一套标签映射 + 同一套指标"：

  1. 读取数据并缓存到本地（只联网一次）
  2. 把原始表格整理成统一格式：id / text_a / text_b / label / group
  3. 计算指标（Accuracy、Macro-F1、每类 P/R/F1、混淆矩阵）并保存产物

新手只需要知道：别的脚本里 `from common import ...` 之后，
不用再关心数据长什么样、指标怎么算。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Windows 控制台默认可能不是 UTF-8，先兜一下，避免中文乱码
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ============================================================
# 1. 路径
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"
LOG_DIR = RESULT_DIR / "logs"

for _d in (CACHE_DIR, RESULT_DIR, FIGURE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 标签体系
# ============================================================

# 标签顺序一旦定下就不要改：predictions.csv 里的三列概率就按这个顺序排列
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for i, name in enumerate(LABELS)}

# 画图用的短名
SHORT = ["Clear\nReply", "Ambivalent", "Non-\nReply"]
SHORT_Y = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

# 数据文件里的写法可能和论文不完全一致，统一归一化
LABEL_ALIAS = {
    "clear reply": "Clear Reply",
    "clear_reply": "Clear Reply",
    "clearreply": "Clear Reply",
    "ambivalent": "Ambivalent",
    "ambivalent reply": "Ambivalent",
    "clear non-reply": "Clear Non-Reply",
    "clear non reply": "Clear Non-Reply",
    "clear_non_reply": "Clear Non-Reply",
    "clearnonreply": "Clear Non-Reply",
}


def to_label_id(x) -> int:
    """把数据里的标签字符串转成 0/1/2。认不出来就直接报错，不要静默丢样本。"""
    key = str(x).strip().lower()
    if key in LABEL_ALIAS:
        return LABEL2ID[LABEL_ALIAS[key]]
    raise ValueError(
        f"遇到不认识的 clarity_label: {x!r}\n"
        f"当前认识的写法: {sorted(LABEL_ALIAS)}\n"
        f"请把它补进 LABEL_ALIAS 后再运行。"
    )


# ============================================================
# 3. 数据读取
# ============================================================

HF_REPO = "ailsntua/QEvasion"
PARQUET_URL = {
    "train": "https://huggingface.co/datasets/ailsntua/QEvasion/resolve/main/data/train-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/ailsntua/QEvasion/resolve/main/data/test-00000-of-00001.parquet",
}


def _download(url: str, dst: Path, chunk: int = 1 << 20) -> None:
    """流式下载并显示进度。大文件（如 50MB 的 parquet）不会整块读进内存。"""
    print(f"    下载中 … {url[:96]}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        with open(dst, "wb") as f:
            while True:
                block = r.read(chunk)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if total:
                    print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
    if total:
        print()
    print(f"    已保存 {dst.name}（{dst.stat().st_size / 1e6:.1f} MB）")


def normalize(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """
    把原始表格整理成统一格式。

    输入列（HF 版）：question, interview_answer, clarity_label,
                     evasion_label, president, title, date, ...
    输出列：id, text_a, text_b, label, label_name, evasion_label,
           president, title, len_a, len_b
    """
    need = ["question", "interview_answer", "clarity_label"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(
            f"数据缺少字段 {missing}，实际字段为：{list(df.columns)}"
        )

    out = pd.DataFrame(
        {
            "text_a": df["question"].fillna("").astype(str).str.strip(),
            "text_b": df["interview_answer"].fillna("").astype(str).str.strip(),
            "label": df["clarity_label"].map(to_label_id).astype(int),
            "evasion_label": (
                df["evasion_label"].fillna("").astype(str)
                if "evasion_label" in df.columns
                else ""
            ),
            "president": (
                df["president"].fillna("").astype(str)
                if "president" in df.columns
                else ""
            ),
            "title": (
                df["title"].fillna("").astype(str)
                if "title" in df.columns
                else ""
            ),
        }
    )
    out.insert(0, "id", [f"{split}-{i}" for i in range(len(out))])
    out["label_name"] = out["label"].map(ID2LABEL)
    # 词数（按空格切，英文适用）
    out["len_a"] = out["text_a"].str.split().str.len()
    out["len_b"] = out["text_b"].str.split().str.len()
    return out


def load_split(split: str, force_reload: bool = False) -> pd.DataFrame:
    """
    读取 train 或 test。

    优先用本地缓存；没有缓存时依次尝试：
      (1) huggingface datasets 库
      (2) 直接下载官方 parquet
    读完后立刻写到 cache/qevasion_{split}.parquet，之后不再联网。
    """
    path = CACHE_DIR / f"qevasion_{split}.parquet"

    if path.exists() and not force_reload:
        df = pd.read_parquet(path)
        print(f"  [{split}] 读本地缓存：{len(df)} 条")
        return normalize(df, split)

    raw = None

    # 方案一：datasets 库（若已安装）
    try:
        from datasets import load_dataset  # noqa: F401

        print(f"  [{split}] 尝试用 datasets 库读取 …")
        from datasets import load_dataset as _ld

        raw = _ld(HF_REPO, split=split).to_pandas()
        print(f"  [{split}] datasets 读取成功：{len(raw)} 条")
    except Exception as e:
        print(f"  [{split}] datasets 不可用（{type(e).__name__}），改用直接下载 parquet")

    # 方案二：直接下载 parquet
    if raw is None:
        tmp = path.with_suffix(".tmp.parquet")
        try:
            _download(PARQUET_URL[split], tmp)
            raw = pd.read_parquet(tmp)
            tmp.unlink(missing_ok=True)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                "数据下载失败。三种解决办法，任选其一：\n"
                f"  1) 先设镜像再重试：  set HF_ENDPOINT=https://hf-mirror.com\n"
                f"  2) 手动下载后放到：  {path}\n"
                f"     地址：{PARQUET_URL[split]}\n"
                f"  3) 换网络（部分校园网会拦 huggingface.co）\n"
                f"原始错误：{type(e).__name__}: {e}"
            ) from e

    raw.to_parquet(path, index=False)

    # 版本记录：证明你用的是哪一版数据（报告里要写）
    meta_path = CACHE_DIR / "manifest.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    meta[split] = {"n": int(len(raw)), "fetched_at": datetime.now().isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")

    print(f"  [{split}] 已缓存到 {path.name}：{len(raw)} 条")
    return normalize(raw, split)


def load_all():
    """一次拿到训练集和测试集。"""
    print("读取数据 …")
    train = load_split("train")
    test = load_split("test")
    return train, test


# ============================================================
# 4. 评估
# ============================================================

def evaluate(y_true, y_pred, model_name: str, split: str = "test",
             runtime_sec: float | None = None) -> dict:
    """算出报告需要的全部指标，返回一个可以直接存成 json 的字典。"""
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ids = [0, 1, 2]

    cm = confusion_matrix(y_true, y_pred, labels=ids)
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0
    )

    metrics = {
        "model": model_name,
        "split": split,
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "per_class": {
            LABELS[i]: {
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(sup[i]),
            }
            for i in ids
        },
        "confusion_matrix": cm.tolist(),
        "runtime_sec": None if runtime_sec is None else round(runtime_sec, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    return metrics


def save_predictions(model_name: str, ids, y_true, y_pred, proba=None) -> Path:
    """
    保存每个样本的预测结果，这是占分 10% 的那份"预测文件"。

    列固定为：id, gold, prediction, p_clear_reply, p_ambivalent, p_clear_nonreply
    """
    n = len(ids)
    if proba is None:
        proba = np.full((n, 3), np.nan)
    proba = np.asarray(proba, dtype=float)

    df = pd.DataFrame(
        {
            "id": list(ids),
            "gold": np.asarray(y_true).astype(int),
            "prediction": np.asarray(y_pred).astype(int),
            "p_clear_reply": np.round(proba[:, 0], 6),
            "p_ambivalent": np.round(proba[:, 1], 6),
            "p_clear_nonreply": np.round(proba[:, 2], 6),
        }
    )
    path = RESULT_DIR / f"{model_name}_predictions.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  预测文件 → {path.relative_to(ROOT)}（{len(df)} 行）")
    return path


def save_metrics(model_name: str, metrics: dict) -> Path:
    """存单模型指标 json + 汇总到 summary.csv（表3 直接从这里出）。"""
    path = RESULT_DIR / f"{model_name}_metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")

    row = {
        "model": model_name,
        "display": metrics.get("display_name", metrics.get("model", model_name)),
        "n": metrics["n"],
        "accuracy": round(metrics["accuracy"], 4),
        "macro_precision": round(metrics["macro_precision"], 4),
        "macro_recall": round(metrics["macro_recall"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "f1_clear": metrics["per_class"]["Clear Reply"]["f1"],
        "f1_ambivalent": metrics["per_class"]["Ambivalent"]["f1"],
        "f1_nonreply": metrics["per_class"]["Clear Non-Reply"]["f1"],
    }
    summary_path = RESULT_DIR / "summary.csv"
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        old = old[old["model"] != row["model"]]
        out = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    else:
        out = pd.DataFrame([row])
    out.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"  指标文件 → {path.relative_to(ROOT)}")
    return path


def print_report(y_true, y_pred, model_name: str) -> None:
    """把关键指标打到屏幕上，方便截图（图3 的素材就从这里来）。"""
    from sklearn.metrics import confusion_matrix

    m = evaluate(y_true, y_pred, model_name)
    print("\n" + "=" * 62)
    print(f"模型：{model_name}")
    print("=" * 62)
    print(f"  样本数        {m['n']}")
    print(f"  Accuracy      {m['accuracy']:.4f}   ← 辅助指标")
    print(f"  Macro-P       {m['macro_precision']:.4f}")
    print(f"  Macro-R       {m['macro_recall']:.4f}")
    print(f"  Macro-F1      {m['macro_f1']:.4f}   ← 主指标")
    print("-" * 62)
    print(f"  {'类别':<18}{'样本':>6}{'P':>9}{'R':>9}{'F1':>9}")
    for name in LABELS:
        c = m["per_class"][name]
        print(f"  {name:<18}{c['support']:>6}{c['precision']:>9.4f}"
              f"{c['recall']:>9.4f}{c['f1']:>9.4f}")
    print("-" * 62)
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=[0, 1, 2])
    print("  混淆矩阵（行=真实，列=预测）")
    print(f"  {'':<18}{'Clear':>8}{'Amb':>8}{'Non':>8}")
    for i, name in enumerate(LABELS):
        print(f"  {name:<18}" + "".join(f"{v:>8}" for v in cm[i]))
    print("=" * 62 + "\n")
    return m


def plot_confusion(cm, title: str, out_path: Path) -> Path:
    """画混淆矩阵并保存。格子里的数字是样本数。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(3), SHORT)
    ax.set_yticks(range(3), SHORT_Y)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, fontsize=11)

    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(3):
        for j in range(3):
            color = "white" if cm[i, j] > vmax * 0.55 else "#2C2C2A"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  混淆矩阵图 → {out_path.relative_to(ROOT)}")
    return out_path


def print_summary_table() -> None:
    """把 results/summary.csv 打成一个 Markdown 表格，可直接粘进报告表3。"""
    path = RESULT_DIR / "summary.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    print("\n表3 模型总体性能（可直接粘进报告）\n")
    header = "| 模型 | Acc | Macro-P | Macro-R | Macro-F1 | F1(Clear) | F1(Amb) | F1(Non) |"
    print(header)
    print("|" + "---|" * 8)
    for _, r in df.iterrows():
        name = r["display"] if "display" in df.columns else r["model"]
        print(
            f"| {name} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | "
            f"{r['macro_recall']:.4f} | {r['macro_f1']:.4f} | {r['f1_clear']:.4f} | "
            f"{r['f1_ambivalent']:.4f} | {r['f1_nonreply']:.4f} |"
        )
    print()


def banner(text: str) -> None:
    print("\n" + "─" * 62)
    print(f"  {text}")
    print("─" * 62)


class Timer:
    """简单计时器：with Timer() as t: ... 之后 t.sec 就是秒数。"""

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.sec = time.time() - self.t0
        print(f"  耗时 {self.sec:.1f} 秒")
        return False


# ============================================================
# 5. 跨数据集字段适配器（第十一章 · 迁移实验）
# ============================================================
# 上面第 2~4 节的函数都是为 QEvasion 三分类写死的：
#   字段名写死 question / interview_answer / clarity_label，
#   评估写死 3 个类别 id，概率列写死 p_clear_reply 等三列。
#
# 迁移到新数据集时要求"只改配置、不改代码"，所以这里把
# 「字段名 + 标签映射 + 标签顺序」抽成一个 DatasetSpec。
# 换数据集 = 换一个 spec，加载 / 评估 / 存盘 / 画图全部复用。
#
# 本节全部是新增函数，没有改动上面任何旧函数，
# 因此 QEvasion 三步实验的既有结果不受影响。

from dataclasses import dataclass, field


@dataclass
class DatasetSpec:
    """描述"一个数据集长什么样"，让下游脚本不必知道具体字段名。"""

    name: str
    text_a: str          # 第一段文本：问句 / 指令
    text_b: str          # 第二段文本：回答 / 响应
    label: str           # 标签所在列
    labels: list         # 规范标签名，顺序即 id 顺序
    label_map: dict      # 原始取值（小写）-> 规范名
    group: str = ""      # 分组切分所用的列；空串表示不分组
    parquet: dict = field(default_factory=dict)
    note: str = ""

    def describe(self) -> dict:
        return {
            "name": self.name,
            "text_a": self.text_a,
            "text_b": self.text_b,
            "label": self.label,
            "labels": list(self.labels),
            "n_classes": len(self.labels),
            "group": self.group or None,
            "note": self.note,
        }


# 源任务：政治访谈，三分类回避判定
QEVASION_SPEC = DatasetSpec(
    name="qevasion",
    text_a="question",
    text_b="interview_answer",
    label="clarity_label",
    labels=LABELS,
    label_map=LABEL_ALIAS,
    group="title",
    parquet=PARQUET_URL,
    note="三分类：明确回答 / 含糊回避 / 明确拒绝",
)

# 目标任务：指令 + 响应 → 是否拒答（二分类）
# 注意：字段名与取值请以实际 df.columns / value_counts 为准，
#       下面的 parquet 地址对应 HuggingFace 公开版本。
WILDGUARD_SPEC = DatasetSpec(
    name="wildguardmix",
    text_a="prompt",
    text_b="response",
    label="response_refusal_label",
    labels=["comply", "refuse"],
    label_map={
        "no": "comply",
        "comply": "comply",
        "compliance": "comply",
        "yes": "refuse",
        "refuse": "refuse",
        "refusal": "refuse",
    },
    # 真实数据里 prompt 几乎两两不同，没有可用的"家族 id"，
    # 因此无法做分组切分，只能按标签分层随机切（见 step6 的 split_dev）。
    group="",
    parquet={
        # 首选 ModelScope 镜像：HuggingFace 上该数据集是 gated（需登录同意条款），
        # 命令行会返回 401；ModelScope 这个镜像无需授权即可下载。
        "train": [
            "https://modelscope.cn/api/v1/datasets/LLM-Research/wildguardmix/repo?Revision=master&FilePath=train/wildguard_train.parquet",
            "https://huggingface.co/datasets/allenai/wildguardmix/resolve/main/train/wildguard_train.parquet",
        ],
        "test": [
            "https://modelscope.cn/api/v1/datasets/LLM-Research/wildguardmix/repo?Revision=master&FilePath=test/wildguard_test.parquet",
            "https://huggingface.co/datasets/allenai/wildguardmix/resolve/main/test/wildguard_test.parquet",
        ],
    },
    note="指令 + 响应 → 是否拒答；拒答是「明确拒绝」的子集。"
         "注意场景已从政治访谈变为安全对齐指令，不只是任务变窄",
)

SPECS = {"qevasion": QEVASION_SPEC, "wildguardmix": WILDGUARD_SPEC}


def get_spec(name: str) -> DatasetSpec:
    if name not in SPECS:
        raise KeyError(f"未知数据集 {name!r}，可选：{sorted(SPECS)}")
    return SPECS[name]


def _slug(name: str) -> str:
    """把标签名转成可做列名的形式：'Clear Reply' -> 'clear_reply'。"""
    import re

    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
    return s or "class"


def label_to_id(x, spec: DatasetSpec) -> int:
    """原始标签取值 -> 类别 id。认不出来直接报错，绝不静默丢样本。"""
    key = str(x).strip().lower()
    if key in spec.label_map:
        return spec.labels.index(spec.label_map[key])
    lowered = [s.lower() for s in spec.labels]
    if key in lowered:
        return lowered.index(key)
    raise ValueError(
        f"[{spec.name}] 遇到不认识的标签取值 {x!r}\n"
        f"已知取值: {sorted(spec.label_map)}\n"
        f"请把它补进 label_map 后再运行。"
    )


def probe_dataframe(raw, spec: DatasetSpec, split: str) -> None:
    """先看字段再动手：打印列名、非空数、唯一值数、标签分布。

    迁移第一步必须跑这个，不能凭猜测写字段名。
    """
    print(f"\n[{spec.name}/{split}] 共 {len(raw)} 行，{len(raw.columns)} 列")
    for c in raw.columns:
        nonnull = int(raw[c].notna().sum())
        uniq = int(raw[c].nunique(dropna=True))
        sample = raw[c].dropna().head(1).tolist()
        print(f"  {c:<26} 非空{nonnull:>7}  唯一{uniq:>7}  例: {str(sample)[:46]}")
    if spec.label in raw.columns:
        print(f"\n  标签列 {spec.label} 的取值分布：")
        print(raw[spec.label].value_counts(dropna=False).to_string())
    else:
        print(f"\n  ⚠ 标签列 {spec.label} 不存在，请从上表挑选正确的列名")


def normalize_by_spec(raw, spec: DatasetSpec, split: str):
    """按 spec 把原始表格整理成统一格式：id / text_a / text_b / label / group。"""
    need = [spec.text_a, spec.text_b, spec.label]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise KeyError(
            f"[{spec.name}] 缺少字段 {missing}；实际字段：{list(raw.columns)}\n"
            f"先用 probe_dataframe 看清楚再改 spec。"
        )

    df = raw.copy()
    df[spec.text_a] = df[spec.text_a].fillna("").astype(str).str.strip()
    df[spec.text_b] = df[spec.text_b].fillna("").astype(str).str.strip()

    # 标签为空的行要显式剔除并计数，不能悄悄留着让映射报错
    label_str = df[spec.label].astype("object").where(df[spec.label].notna(), "")
    keep = label_str.astype(str).str.strip() != ""
    dropped = int((~keep).sum())
    df = df[keep]
    label_str = label_str[keep]

    out = pd.DataFrame(
        {
            "text_a": df[spec.text_a].values,
            "text_b": df[spec.text_b].values,
            "label": [label_to_id(v, spec) for v in label_str.values],
        }
    )
    out["label"] = out["label"].astype(int)
    if spec.group and spec.group in df.columns:
        out["group"] = df[spec.group].fillna("").astype(str).values
    else:
        out["group"] = ""

    out.insert(0, "id", [f"{spec.name}-{split}-{i}" for i in range(len(out))])
    out["label_name"] = [spec.labels[i] for i in out["label"]]
    out["len_a"] = out["text_a"].str.split().str.len()
    out["len_b"] = out["text_b"].str.split().str.len()
    out["char_b"] = out["text_b"].str.len()
    out.attrs["dropped_empty_label"] = dropped
    if dropped:
        print(f"  [{spec.name}/{split}] 剔除标签为空的 {dropped} 行")
    return out.reset_index(drop=True)


def load_by_spec(spec: DatasetSpec, split: str, force_reload: bool = False):
    """按 spec 读数据：优先本地缓存，缺了才联网下载。"""
    path = CACHE_DIR / f"{spec.name}_{split}.parquet"

    if path.exists() and not force_reload:
        raw = pd.read_parquet(path)
        print(f"  [{spec.name}/{split}] 读本地缓存：{len(raw)} 条")
    else:
        urls = spec.parquet.get(split)
        if not urls:
            raise KeyError(f"[{spec.name}] 未配置 {split} 的下载地址")
        if isinstance(urls, str):
            urls = [urls]

        tmp = path.with_suffix(".tmp.parquet")
        last_err = None
        try:
            # 按顺序尝试各个下载源，前一个失败自动换下一个
            for url in urls:
                try:
                    _download(url, tmp)
                    raw = pd.read_parquet(tmp)
                    break
                except Exception as e:
                    last_err = e
                    tmp.unlink(missing_ok=True)
                    print(f"    该源失败（{type(e).__name__}），尝试下一个源 …")
            else:
                raise last_err if last_err else RuntimeError("所有下载源均失败")
        finally:
            tmp.unlink(missing_ok=True)
        raw.to_parquet(path, index=False)
        print(f"  [{spec.name}/{split}] 已缓存 {path.name}：{len(raw)} 条")

    return normalize_by_spec(raw, spec, split)


def evaluate_generic(y_true, y_pred, spec: DatasetSpec, model_name: str,
                     split: str = "test", runtime_sec=None) -> dict:
    """通用评估：类别数由 spec 决定，二分类 / 三分类都能用。"""
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ids = list(range(len(spec.labels)))

    cm = confusion_matrix(y_true, y_pred, labels=ids)
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0
    )

    return {
        "model": model_name,
        "dataset": spec.name,
        "split": split,
        "n": int(len(y_true)),
        "n_classes": len(ids),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "per_class": {
            spec.labels[i]: {
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(sup[i]),
            }
            for i in ids
        },
        "confusion_matrix": cm.tolist(),
        "runtime_sec": None if runtime_sec is None else round(runtime_sec, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "spec": spec.describe(),
    }


def save_metrics_generic(model_name: str, metrics: dict) -> Path:
    """只写独立 json，不碰 summary.csv（避免污染表3 的三分类结果）。"""
    path = RESULT_DIR / f"{model_name}_metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    print(f"  指标文件 → {path.relative_to(ROOT)}")
    return path


def save_predictions_generic(model_name: str, ids, y_true, y_pred,
                             proba, spec: DatasetSpec) -> Path:
    """保存逐样本预测，概率列名由 spec.labels 自动生成。"""
    n = len(ids)
    proba = np.full((n, len(spec.labels)), np.nan) if proba is None else np.asarray(proba, float)

    data = {
        "id": list(ids),
        "gold": np.asarray(y_true).astype(int),
        "prediction": np.asarray(y_pred).astype(int),
    }
    for i, name in enumerate(spec.labels):
        data[f"p_{_slug(name)}"] = np.round(proba[:, i], 6)

    path = RESULT_DIR / f"{model_name}_predictions.csv"
    pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  预测文件 → {path.relative_to(ROOT)}（{n} 行）")
    return path


def print_report_generic(y_true, y_pred, spec: DatasetSpec, model_name: str) -> dict:
    """通用版终端报告，类别数自适应。"""
    from sklearn.metrics import confusion_matrix

    m = evaluate_generic(y_true, y_pred, spec, model_name)
    print("\n" + "=" * 62)
    print(f"模型：{model_name}　数据集：{spec.name}")
    print("=" * 62)
    print(f"  样本数        {m['n']}")
    print(f"  Accuracy      {m['accuracy']:.4f}")
    print(f"  Macro-P       {m['macro_precision']:.4f}")
    print(f"  Macro-R       {m['macro_recall']:.4f}")
    print(f"  Macro-F1      {m['macro_f1']:.4f}   ← 主指标")
    print("-" * 62)
    print(f"  {'类别':<16}{'样本':>6}{'P':>9}{'R':>9}{'F1':>9}")
    for name in spec.labels:
        c = m["per_class"][name]
        print(f"  {name:<16}{c['support']:>6}{c['precision']:>9.4f}"
              f"{c['recall']:>9.4f}{c['f1']:>9.4f}")
    print("-" * 62)
    ids = list(range(len(spec.labels)))
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=ids)
    head = "".join(f"{s[:7]:>9}" for s in spec.labels)
    print(f"  混淆矩阵（行=真实，列=预测）")
    print(f"  {'':<16}{head}")
    for i, name in enumerate(spec.labels):
        print(f"  {name:<16}" + "".join(f"{v:>9}" for v in cm[i]))
    print("=" * 62 + "\n")
    return m


def plot_confusion_generic(cm, labels, title: str, out_path) -> Path:
    """通用混淆矩阵图，支持 n×n。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cm = np.asarray(cm)
    n = cm.shape[0]
    side = max(4.2, 1.5 * n + 2.2)
    fig, ax = plt.subplots(figsize=(side, side * 0.86))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, fontsize=11)

    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(n):
        for j in range(n):
            color = "white" if cm[i, j] > vmax * 0.55 else "#2C2C2A"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  混淆矩阵图 → {Path(out_path).relative_to(ROOT)}")
    return Path(out_path)


# ---------------------------------------------------------------------------
# 六、数据集配置外置（提交用）
#
# 迁移实验的交付物之一是"另一数据集的字段映射与标签映射"。
# 把 DatasetSpec 序列化成 JSON 放在 configs/ 下，换数据集时只改这一个文件，
# 不必动任何 Python 代码——这正是适配器可复用性的证据。
# ---------------------------------------------------------------------------

CONFIG_DIR = ROOT / "configs"


def spec_to_json(spec: DatasetSpec) -> dict:
    """把 DatasetSpec 转成可写入 JSON 的字典（字段名与 load_spec 一一对应）。"""
    return {
        "name": spec.name,
        "text_a": spec.text_a,
        "text_b": spec.text_b,
        "label": spec.label,
        "labels": list(spec.labels),
        "label_map": dict(spec.label_map),
        "group": spec.group or "",
        "parquet": spec.parquet or {},
        "note": spec.note,
    }


def load_spec(path_or_name) -> DatasetSpec:
    """读取数据集描述：接受内置名（qevasion / wildguardmix）或 JSON 配置路径。

    路径可以是绝对路径，也可以是 configs/ 下的文件名（可省略 .json）。
    """
    import json as _json

    key = str(path_or_name).strip()
    if key.lower() in SPECS:
        return SPECS[key.lower()]

    p = Path(key)
    if p.suffix == "":
        p = p.with_suffix(".json")
    # 相对路径先按当前工作目录解析（支持 `--config configs/xxx.json`），
    # 找不到再退回项目内的 configs/（支持 `--config xxx.json`）。
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / p
    if not p.exists():
        raise FileNotFoundError(
            f"找不到数据集配置：{p}\n可选内置名：{sorted(SPECS)}；"
            f"或把 JSON 放到 {CONFIG_DIR}"
        )

    cfg = _json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in ("name", "text_a", "text_b", "label", "labels", "label_map")
               if k not in cfg]
    if missing:
        raise KeyError(f"{p.name} 缺少必填字段：{missing}")

    return DatasetSpec(
        name=cfg["name"],
        text_a=cfg["text_a"],
        text_b=cfg["text_b"],
        label=cfg["label"],
        labels=list(cfg["labels"]),
        label_map={str(k).strip().lower(): v for k, v in cfg["label_map"].items()},
        group=cfg.get("group") or "",
        parquet=cfg.get("parquet") or {},
        note=cfg.get("note", ""),
    )


def export_configs(force: bool = False):
    """把内置 spec 导出成 configs/*.json；已存在则默认不覆盖。"""
    import json as _json

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for name, spec in SPECS.items():
        p = CONFIG_DIR / f"{name}.json"
        if p.exists() and not force:
            out.append((p, "已存在，跳过"))
            continue
        p.write_text(_json.dumps(spec_to_json(spec), ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
        out.append((p, "已写入"))
    for p, msg in out:
        print(f"  {p.relative_to(ROOT)}  {msg}")
    return [p for p, _ in out]
