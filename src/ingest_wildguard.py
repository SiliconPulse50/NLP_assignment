# -*- coding: utf-8 -*-
"""
ingest_wildguard.py — 把手动下载的 WildGuardMix parquet 接进项目

背景：allenai/wildguardmix 在 HuggingFace 上是 gated（门控）数据集，
命令行下载会返回 401。用浏览器登录并同意条款后手动下载，再跑本脚本。

它会做三件事：
  1. 复制成 cache/wildguardmix_{train,test}.parquet（脚本认这个名字）
  2. 打印真实字段与标签分布
  3. 校验 WILDGUARD_SPEC 的字段名、标签映射是否对得上，不一致就明确报错

用法：
  python src/ingest_wildguard.py --scan
  python src/ingest_wildguard.py --train "C:/path/wildguard_train.parquet" \
                                 --test  "C:/path/wildguard_test.parquet"
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CACHE_DIR, ROOT, WILDGUARD_SPEC


def find_in_downloads() -> dict:
    """在常见下载目录里找两个 parquet。"""
    hits = {}
    for base in [Path.home() / "Downloads", Path.home() / "下载", Path.home() / "Desktop"]:
        if not base.is_dir():
            continue
        for p in base.rglob("*.parquet"):
            name = p.name.lower()
            if "wildguard" in name and "train" in name:
                hits.setdefault("train", p)
            elif "wildguard" in name and "test" in name:
                hits.setdefault("test", p)
    return hits


def check(p: Path, split: str) -> bool:
    dst = CACHE_DIR / f"{WILDGUARD_SPEC.name}_{split}.parquet"
    shutil.copy2(p, dst)
    print(f"\n[{split}] {p.name} → {dst.relative_to(ROOT)}")

    df = pd.read_parquet(dst)
    print(f"  行数 {len(df)}　列数 {len(df.columns)}")
    print("  字段：")
    for c in df.columns:
        nonnull = int(df[c].notna().sum())
        print(f"    {c:<26} 非空 {nonnull:>7}")

    need = [WILDGUARD_SPEC.text_a, WILDGUARD_SPEC.text_b, WILDGUARD_SPEC.label]
    missing = [c for c in need if c not in df.columns]
    if missing:
        print(f"  ✗ 缺少 spec 需要的字段 {missing}")
        print("    请把真实字段名填进 common.py 的 WILDGUARD_SPEC，再重跑。")
        return False

    print(f"\n  标签列 {WILDGUARD_SPEC.label} 取值分布：")
    print("  " + df[WILDGUARD_SPEC.label].value_counts(dropna=False)
          .to_string().replace("\n", "\n  "))
    unknown = {str(v).strip().lower() for v in df[WILDGUARD_SPEC.label].dropna().unique()
               } - set(WILDGUARD_SPEC.label_map)
    if unknown:
        print(f"  ! 有未映射的标签取值 {sorted(unknown)}，需要补进 label_map")

    empty_resp = int((df[WILDGUARD_SPEC.text_b].fillna("").astype(str).str.strip() == "").sum())
    if empty_resp:
        print(f"  ! {empty_resp} 条 response 为空 —— 要先决定它们算拒答还是剔除")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train")
    ap.add_argument("--test")
    ap.add_argument("--scan", action="store_true", help="自动在下载目录里找")
    args = ap.parse_args()

    paths = {}
    if args.train:
        paths["train"] = Path(args.train).expanduser()
    if args.test:
        paths["test"] = Path(args.test).expanduser()

    if args.scan or not paths:
        print("自动查找下载目录 …")
        found = find_in_downloads()
        for k, v in found.items():
            paths.setdefault(k, v)
            print(f"  找到 {k}: {v}")

    if not paths:
        print("\n没找到文件。请先用浏览器下载这两个：")
        print("  https://huggingface.co/datasets/allenai/wildguardmix/resolve/main/train/wildguard_train.parquet")
        print("  https://huggingface.co/datasets/allenai/wildguardmix/resolve/main/test/wildguard_test.parquet")
        print("再用 --train / --test 指定路径。")
        raise SystemExit(1)

    ok = True
    for split in ("train", "test"):
        if split in paths and paths[split].exists():
            ok &= check(paths[split], split)
        else:
            print(f"\n[{split}] 未提供文件")
            ok = False

    if ok:
        print("\n✓ 校验通过，可以直接跑：")
        print("    python src/step6_migrate.py --stage all --data real")


if __name__ == "__main__":
    main()
