# 对话问答回避检测与跨场景迁移分析

自然语言处理课程大作业。在 QEvasion 数据集（问题 + 回答 → 明确回答 / 含糊回避 / 明确拒绝三分类）上完成从基线到微调的完整实验，并通过统一字段适配器迁移到 WildGuardMix（指令 + 响应 → 是否拒答二分类），最后做「数据效率」扩展实验。

## 实验概览

| 阶段 | 模型 | Macro-F1 |
|---|---|---|
| 地板 | 多数类基线（全猜 Ambivalent） | 0.2672 |
| 基线 A | TF-IDF + 逻辑回归 | 0.4505 |
| 基线 B | E5-small-v2 冻结句向量 + 逻辑回归 | 0.4715 |
| 最终模型 | RoBERTa-base 句对微调（6 轮，balanced 权重） | **0.6036** |

跨场景迁移（QEvasion → WildGuardMix）：

| 设置 | Macro-F1 |
|---|---|
| S0 目标域地板 | 0.4022 |
| S1a 零样本直接迁移 | 0.7066 |
| S1b 阈值校准 | 0.7078 |
| S2 适配后训练（3 轮） | **0.8743** |

数据效率扩展（目标域标注量对迁移后性能的影响）：

| 标注量 | 样本数 | Macro-F1 |
|---|---|---|
| 10% | 800 | 0.8590 |
| 30% | 2400 | 0.8727 |
| 100% | 8000 | 0.8894 |

## 目录结构

```
src/            实验代码（step0 数据检查 → step7 数据效率）
configs/        数据集字段适配器配置（qevasion.json / wildguardmix.json）
results/        指标、预测文件（含混淆矩阵、逐类 P/R/F1）
figures/        图表（标签分布、长度分布、学习曲线、迁移对比、数据效率曲线）
复现说明.md      环境、随机种子、运行命令
requirements.txt 依赖清单
```

## 复现

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 全部基线（不含微调，CPU 即可，约 3~5 分钟）
python src/run_all.py

# 含 RoBERTa 微调（需 GPU）
python src/run_all.py --with-finetune

# 跨场景迁移实验
python src/step6_migrate.py --stage all --data real --config configs/wildguardmix.json

# 数据效率扩展（10% / 30% / 100%）
python src/step7_data_efficiency.py
```

## 关键设计

- **统一字段适配器**：换数据集只改 `configs/*.json` 的 `text_a / text_b / label / label_map`，不改任何 `.py`。
- **统一评估口径**：所有模型共用同一 `evaluate_generic`，Macro-F1 + 类别级 P/R/F1 + 混淆矩阵。
- **固定随机种子**：全局 `SEED = 42`；已知局限是 GPU 训练存在非确定性（同配置重复可差约 2 点），报告已注明。

## 环境

Python 3.13 · PyTorch 2.11+cu128 · transformers 5.x · scikit-learn 1.9 · RTX 5060（8GB）

## 说明

预训练权重（`models/`，479MB）与数据缓存（`cache/`，68MB）未纳入版本控制，复现时按《复现说明.md》自动下载。

## 个人贡献与工具使用说明

本项目由本人完成实验设计、数据检查、标签口径确认、实验运行、结果核对与错误分析。代码骨架、部分函数实现和文档润色使用 AI 辅助生成，本人负责逐段理解、调试、参数调整、复现验证和结果解释。

