"""ETTh1 真实数据首跑：DLinear 骨干 → 缓存 → 静态/ACI × 3γ × 3 水平 → L0–L4 阶梯。

对应《实验设计v4_覆盖率审计》§11.1。输出：
  cache/etth1_forecasts.npz     骨干缓存（Fix2：唯一训练成本）
  results/etth1_ladder.csv      每方法×水平 的 L0–L4 + 联合覆盖 + Winkler + 宽度
  results/fig1_ladder.png       阶梯图（论文图 1 候选）
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.metrics import coverage_gap_ladder, joint_coverage, winkler
from cp_audit.protocol import (ETTH1_SPLITS, HORIZON, LOOKBACK, aci_cellwise,
                               build_cache, exante_buckets, load_cache,
                               load_etth1, make_windows, static_conformal_cellwise)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "ETTh1.csv")
CACHE = os.path.join(BASE, "cache", "etth1_forecasts.npz")
OUT = os.path.join(BASE, "results")

ALPHAS = {"80": 0.20, "90": 0.10, "95": 0.05}
GAMMAS = [0.01, 0.05, 0.2]  # Fix4：ACI 三档
ACI_BUFFER = 500


def main():
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    series = load_etth1(DATA)
    print(f"ETTh1 loaded: {series.shape}")

    # 1) 骨干 + 缓存（Fix2：训练只发生在这里）
    if os.path.exists(CACHE):
        print("cache hit:", CACHE)
        cache = load_cache(CACHE)
    else:
        t0 = time.time()
        cache = build_cache(series, CACHE)
        print(f"backbone trained + cached in {time.time() - t0:.1f}s")

    y_true, y_pred = cache["y_true"], cache["y_pred"]
    print("test cache:", y_true.shape)

    # 2) 校准段分数（静态、固定缓冲）
    cal_lo, cal_hi = ETTH1_SPLITS["cal"]
    Xcal, Ycal = make_windows(series, cal_lo, cal_hi, LOOKBACK, HORIZON)
    # 校准段点预测：复用同一骨干 → 重新预测（无训练成本）
    from cp_audit.protocol import DLinearRidge
    Xtr, Ytr = make_windows(series, *ETTH1_SPLITS["train"], LOOKBACK, HORIZON)
    model = DLinearRidge().fit(Xtr, Ytr)
    pcal = model.predict(Xcal)
    cal_scores = np.abs(Ycal - pcal).transpose(0, 2, 1)  # (N, C, H)
    print("cal scores:", cal_scores.shape)

    # 3) ex-ante 桶（防泄漏：窗口起点前 48 点 std，训练段分位数边界）
    buckets_wc = exante_buckets(series, cache["win_start"])  # (N, C)
    buckets_full = np.repeat(buckets_wc[:, :, None], HORIZON, axis=2)  # (N, C, H)

    rows = []
    covered_cache = None
    for lname, alpha in ALPHAS.items():
        # --- 静态 split conformal（全缓冲） ---
        lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, alpha)
        cov = ((y_true >= lo) & (y_true <= hi))
        lad = coverage_gap_ladder(cov, buckets=buckets_full, alpha=alpha)
        rows.append(dict(method="static", gamma="", alpha=alpha, level=lname,
                         **{k: round(v, 4) for k, v in lad.items()},
                         joint=round(joint_coverage(cov), 4),
                         winkler=round(winkler(y_true, lo, hi, alpha), 2),
                         width=round(float(np.mean(hi - lo)), 2)))
        if lname == "95":
            covered_cache = cov

        # --- ACI × γ（Fix4） ---
        for g in GAMMAS:
            lo_a, hi_a, info_a = aci_cellwise(y_true, y_pred, cal_scores, alpha, gamma=g,
                                              buffer=ACI_BUFFER)
            cov_a = ((y_true >= lo_a) & (y_true <= hi_a))
            lad_a = coverage_gap_ladder(cov_a, buckets=buckets_full, alpha=alpha)
            rows.append(dict(method="aci", gamma=g, alpha=alpha, level=lname,
                             **{k: round(v, 4) for k, v in lad_a.items()},
                             joint=round(joint_coverage(cov_a), 4),
                             winkler=round(winkler(y_true, lo_a, hi_a, alpha), 2),
                             width=round(float(np.mean(hi_a - lo_a)), 2),
                             floor_hit=round(info_a["floor_hit_rate"], 4)))
            print(f"done {lname} aci γ={g} 触底率={info_a['floor_hit_rate']:.3f}")

    # 4) 输出 CSV
    import csv
    keys = ["method", "gamma", "alpha", "level", "L0", "L1", "L2", "L3", "L4",
            "joint", "winkler", "width", "floor_hit"]
    with open(os.path.join(OUT, "etth1_ladder.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print("saved:", os.path.join(OUT, "etth1_ladder.csv"))

    # 5) 图 1 候选：静态方法 95% 水平的阶梯
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        lad = coverage_gap_ladder(covered_cache, buckets=buckets_full, alpha=0.05)
        layers = ["L0", "L1", "L2", "L3", "L4"]
        vals = [lad[k] for k in layers]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(layers, vals, marker="o")
        ax.set_ylabel("coverage gap Δ (max |cov_g - (1-α)|)")
        ax.set_xlabel("conditioning level (coarse → fine)")
        ax.set_title("ETTh1, static split conformal, nominal 95% (DLinear backbone)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig1_ladder.png"), dpi=150)
        print("saved:", os.path.join(OUT, "fig1_ladder.png"))
    except Exception as e:  # matplotlib 缺席时降级为只出 CSV
        print("plot skipped:", e)

    # 摘要打印
    print("\n=== ladder (static, 95%) ===")
    print({k: round(v, 4) for k, v in coverage_gap_ladder(covered_cache, buckets=buckets_full, alpha=0.05).items()})
    print("joint coverage:", round(joint_coverage(covered_cache), 4))


if __name__ == "__main__":
    main()

