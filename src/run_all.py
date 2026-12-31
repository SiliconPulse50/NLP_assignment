"""一键复现入口：从读取数据到生成指标文件。

用途：让同学在新环境里用一条命令跑出全部结果，
     不需要逐个记 step0~step6 的调用顺序。

用法
----
    python src/run_all.py --list              # 只看会跑哪些步骤，不执行
    python src/run_all.py                     # 跑全部实验（不含微调，约 3~5 分钟）
    python src/run_all.py --with-finetune     # 加上 RoBERTa 微调（需要 GPU，约 20~40 分钟）
    python src/run_all.py --only step2        # 只跑指定步骤
    python src/run_all.py --with-migrate      # 追加跨场景迁移实验（S0/S1/S2）

为什么微调默认不跑：它依赖 GPU 与 ~500MB 预训练权重下载，
放在默认路径里会让"新环境复现"变成一次几十分钟的等待。
但只要你带上 --with-finetune，它跑的就是与报告完全相同的配置。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
LOG_DIR = ROOT / "results" / "logs"

# (脚本名, 中文说明, 是否默认执行)
STEPS = [
    ("step0_eda.py",             "数据检查与探索性分析（表1、图1、图2）", True),
    ("step1_majority.py",        "多数类基线（性能地板）",               True),
    ("step2_tfidf_lr.py",        "TF-IDF + 逻辑回归（基线 A）",          True),
    ("step3_embed_lr.py",        "冻结句向量 + 逻辑回归（基线 B）",       True),
    ("step4_finetune.py",        "RoBERTa 句对微调（需 GPU）",           False),
    ("step5_error_analysis.py",  "错误分析（表5、误判方向与长度分层）",   True),
]

MIGRATE = ("step6_migrate.py", "跨场景迁移（S0 地板 / S1 直接迁移 / S2 适配训练）")

# 与报告一致的配置。写在这里而不是靠环境变量记忆，
# 是为了让"复现"不依赖某次终端里残留的变量。
FIXED_ENV = {"PYTHONIOENCODING": "utf-8"}

# 本地已缓存预训练权重时走离线，避免联网检查超时；
# 新环境没有缓存则保持联网，否则第一次运行会直接失败。
if (Path.home() / ".cache" / "huggingface" / "hub").exists():
    FIXED_ENV["HF_HUB_OFFLINE"] = "1"


def show_plan(only: set[str] | None, with_finetune: bool, with_migrate: bool) -> list[tuple]:
    plan = []
    for name, desc, default_on in STEPS:
        on = default_on or (with_finetune and name.startswith("step4"))
        if only:
            on = name.split("_")[0] in only or name in only
        if on:
            plan.append((name, desc))
    if with_migrate and not only:
        plan.append(MIGRATE)
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description="一键复现全部实验")
    ap.add_argument("--list", action="store_true", help="只打印执行计划，不运行")
    ap.add_argument("--with-finetune", action="store_true", help="包含 RoBERTa 微调（需 GPU）")
    ap.add_argument("--with-migrate", action="store_true", help="包含跨场景迁移实验")
    ap.add_argument("--only", nargs="+", default=None,
                    help="只跑指定步骤，如 --only step2 step3")
    args = ap.parse_args()

    only = set(args.only) if args.only else None
    plan = show_plan(only, args.with_finetune, args.with_migrate)

    print("=" * 68)
    print("  一键复现：对话问答回避检测")
    print(f"  工作目录  {ROOT}")
    print(f"  Python    {sys.version.split()[0]}  ({sys.executable})")
    print(f"  随机种子  42（各脚本内 SEED=42）")
    print("=" * 68)
    for i, (name, desc) in enumerate(plan, 1):
        flag = "  [需 GPU]" if name.startswith("step4") else ""
        print(f"  {i}. {name:<24} {desc}{flag}")
    if not plan:
        print("  （没有匹配的步骤）")
        return 1
    if args.list:
        print("\n  以上为执行计划，未实际运行。")
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **FIXED_ENV}
    t_all = time.time()
    failures = []

    for i, (name, desc) in enumerate(plan, 1):
        script = SRC / name
        if not script.exists():
            print(f"\n[{i}/{len(plan)}] {name}  跳过：文件不存在")
            failures.append((name, "文件不存在"))
            continue

        print(f"\n{'=' * 68}\n[{i}/{len(plan)}] {name}  {desc}\n{'=' * 68}")
        t0 = time.time()
        log_path = LOG_DIR / f"run_all_{name.replace('.py', '')}.log"
        with open(log_path, "w", encoding="utf-8") as fh:
            proc = subprocess.run([sys.executable, "-u", str(script)],
                                  cwd=str(SRC), env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace")
            fh.write(proc.stdout or "")
        tail = (proc.stdout or "").strip().splitlines()[-12:]
        for line in tail:
            print("   ", line)
        dur = time.time() - t0
        status = "完成" if proc.returncode == 0 else f"失败（exit {proc.returncode}）"
        print(f"    → {status}，耗时 {dur:.1f} 秒，日志 {log_path.relative_to(ROOT)}")
        if proc.returncode != 0:
            failures.append((name, f"exit {proc.returncode}"))

    total = time.time() - t_all
    print(f"\n{'=' * 68}")
    if failures:
        print(f"  有 {len(failures)} 个步骤失败：")
        for name, why in failures:
            print(f"    - {name}: {why}")
        print(f"  总耗时 {total:.1f} 秒")
        return 1
    print(f"  全部完成，总耗时 {total:.1f} 秒")
    print(f"  指标文件在 results/*.json，预测文件在 results/*_predictions.csv")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
