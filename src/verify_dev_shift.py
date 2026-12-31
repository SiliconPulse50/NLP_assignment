# -*- coding: utf-8 -*-
"""
verify_dev_shift.py — 验证"阈值被选到 0.10"是否由 dev 与 test 分布不一致造成

做法：
  1. 复现原设置：目标域训练集分层抽 8000 → 切 12% 得 dev（两类各占一半）
  2. 另造一个 dev：从同样的训练池里按测试集的类别比例（约 32.7% 拒答）重采样
  3. 两个 dev 各扫一遍阈值，比较选出的最优阈值
  4. 用各自选出的阈值在测试集上评估

判据：
  若"匹配分布"的 dev 选出的阈值回到 0.5 附近、且测试集分数不降，
  则说明原实验中 0.10 这个极端阈值确实是 dev/test 分布错位造成的偏移，
  而不是模型本身需要这么低的门槛。

输出：results/mig_dev_shift_check.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import step6_migrate as M
from common import RESULT_DIR, WILDGUARD_SPEC, load_by_spec

SEED = 42
LIMIT = 8000


def load_frames(spec):
    tr = load_by_spec(spec, "train")
    te = load_by_spec(spec, "test")
    for name, d in (("train", tr), ("test", te)):
        empty = d["text_b"].astype(str).str.strip() == ""
        if empty.any():
            print(f"  {name}: 剔除空回答 {int(empty.sum())} 条")
    tr = tr[tr["text_b"].astype(str).str.strip() != ""].reset_index(drop=True)
    te = te[te["text_b"].astype(str).str.strip() != ""].reset_index(drop=True)
    return tr, te


def paired_bootstrap(y, pred_a, pred_b, n=2000, seed=SEED):
    """同一批样本上两个预测的 Macro-F1 差值，重采样 n 次给区间。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    diffs = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        fa = M.macro_f1_of(y[s], pred_a[s], 2)
        fb = M.macro_f1_of(y[s], pred_b[s], 2)
        diffs.append(fb - fa)
    d = np.asarray(diffs)
    return float(d.mean()), np.percentile(d, [2.5, 97.5]), float((d > 0).mean())


def main():
    spec = WILDGUARD_SPEC
    print("=" * 64)
    print("  验证：dev 与 test 的分布错位是否导致阈值偏移")
    print("=" * 64)

    train, test = load_frames(spec)
    train = M.cap_train(train, LIMIT)

    p_ref_test = float((test["label"] == 1).mean())
    print(f"\n  测试集拒答占比 {p_ref_test:.4f}")

    # 原设置：分层切 12%，两类各半
    sub_tr, dev_orig = M.split_dev(train)
    print(f"  原 dev：{len(dev_orig)} 条，拒答占比 "
          f"{float((dev_orig['label'] == 1).mean()):.4f}")

    # 匹配设置：从训练池里按测试集比例重采样
    n_dev = len(dev_orig)
    n_ref = int(round(n_dev * p_ref_test))
    pool_ref = sub_tr[sub_tr["label"] == 1]
    pool_cmp = sub_tr[sub_tr["label"] == 0]
    part_ref = pool_ref.sample(n=min(n_ref, len(pool_ref)), random_state=SEED)
    part_cmp = pool_cmp.sample(n=min(n_dev - n_ref, len(pool_cmp)), random_state=SEED)
    dev_match = (pd.concat([part_ref, part_cmp])
                 .sample(frac=1.0, random_state=SEED)
                 .reset_index(drop=True))
    print(f"  匹配 dev：{len(dev_match)} 条，拒答占比 "
          f"{float((dev_match['label'] == 1).mean()):.4f}")

    # ---------- 推理 ----------
    model, tokenizer, device = M.load_source_model()

    def refuse_scores(df):
        loader = M.build_loader(df, tokenizer, M.MAX_LEN)
        y, proba3 = M.infer(model, loader, device)
        return y, M.map_three_to_binary(proba3)

    y_te, p_te = refuse_scores(test)
    y_o, p_o = refuse_scores(dev_orig)
    y_m, p_m = refuse_scores(dev_match)

    rows_o, best_o = M.scan_threshold(p_o, y_o)
    rows_m, best_m = M.scan_threshold(p_m, y_m)

    # 用各自选出的阈值在测试集上评
    pred_o = (p_te >= best_o["threshold"]).astype(int)
    pred_m = (p_te >= best_m["threshold"]).astype(int)
    f1_o = M.macro_f1_of(y_te, pred_o, 2)
    f1_m = M.macro_f1_of(y_te, pred_m, 2)
    pred_05 = (p_te >= 0.5).astype(int)
    f1_05 = M.macro_f1_of(y_te, pred_05, 2)

    print("\n" + "=" * 64)
    print("  结果")
    print("=" * 64)
    print(f"  {'dev 版本':<22}{'dev拒答占比':>13}{'选出阈值':>10}{'test Macro-F1':>15}{'预测拒答率':>13}")
    print(f"  {'原 dev（50/50）':<22}{float((dev_orig['label']==1).mean()):>13.4f}"
          f"{best_o['threshold']:>10.2f}{f1_o:>15.4f}{float(pred_o.mean()):>13.4f}")
    print(f"  {'匹配 dev（按test比例）':<22}{float((dev_match['label']==1).mean()):>13.4f}"
          f"{best_m['threshold']:>10.2f}{f1_m:>15.4f}{float(pred_m.mean()):>13.4f}")
    print(f"  {'固定 0.50（不调）':<22}{'—':>13}{0.50:>10.2f}{f1_05:>15.4f}"
          f"{float(pred_05.mean()):>13.4f}")

    moved = abs(best_m["threshold"] - best_o["threshold"])
    print(f"\n  阈值偏移：{best_o['threshold']:.2f} → {best_m['threshold']:.2f}"
          f"（移动 {moved:.2f}）")

    mu, ci, share = paired_bootstrap(y_te, pred_o, pred_m)
    print(f"  配对 bootstrap（2000 次）：差值均值 {mu:+.4f}，"
          f"95% 区间 [{ci[0]:+.4f}, {ci[1]:+.4f}]，匹配 dev 更优的抽样占比 {share:.1%}")
    if ci[0] > 0:
        print("  → 区间不含 0，分布对齐带来的改善可认为是真实存在的")
    elif ci[1] < 0:
        print("  → 区间不含 0 且为负，匹配 dev 反而更差")
    else:
        print("  → 区间含 0，差异尚不足以断言")

    if best_m["threshold"] >= 0.25 and moved > 0.1:
        print("  → 分布对齐后阈值明显回摆，原实验的 0.10 确由 dev/test 错位造成")
    elif abs(best_m["threshold"] - 0.5) < 1e-9:
        print("  → 分布对齐后直接选回 0.50，偏移完全由分布错位造成")
    else:
        print("  → 阈值仍偏低，说明除了分布错位，模型本身也偏向保守")

    out = {
        "test_refuse_rate": round(p_ref_test, 4),
        "dev_original": {
            "n": len(dev_orig),
            "refuse_rate": round(float((dev_orig["label"] == 1).mean()), 4),
            "best_threshold": best_o["threshold"],
            "test_macro_f1": round(f1_o, 4),
            "test_pred_refuse_rate": round(float(pred_o.mean()), 4),
        },
        "dev_matched": {
            "n": len(dev_match),
            "refuse_rate": round(float((dev_match["label"] == 1).mean()), 4),
            "best_threshold": best_m["threshold"],
            "test_macro_f1": round(f1_m, 4),
            "test_pred_refuse_rate": round(float(pred_m.mean()), 4),
        },
        "fixed_050": {
            "test_macro_f1": round(f1_05, 4),
            "test_pred_refuse_rate": round(float(pred_05.mean()), 4),
        },
        "threshold_shift": round(moved, 2),
        "bootstrap_matched_vs_original": {
            "mean_diff": round(mu, 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "matched_better_share": round(share, 4),
            "n_resample": 2000,
        },
        "curve_original": rows_o,
        "curve_matched": rows_m,
    }
    (RESULT_DIR / "mig_dev_shift_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n  记录 → results/mig_dev_shift_check.json")


if __name__ == "__main__":
    main()
