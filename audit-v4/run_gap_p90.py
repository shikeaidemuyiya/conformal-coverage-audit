"""第 11 轮评审 §四/§五：max 身份效应旁证 + 受控退化测量。

对 16 组合（95% 层）输出：
  1. static 与 static-norm v2 在 **L4big 组集合**上的 gap 分布 mean/p90/max
     （max 对"最差组身份"敏感，mean/p90 不敏感；若 norm 的 max 大动而 mean/p90
     不动 → "骨干依赖"是身份效应，不是机制）。
  2. 逐 (c,h) 尺度拟合 R²（|resid| ~ a + b·σ_in，cal 段）的中位/p90/R²>0.1 占比
     ——只作"受控退化"的描述性测量，不作因果解释。

输出 results/gap_p90_check.csv（每组合一行）。
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import cal_scores_from_cache
from cp_audit.protocol import (HORIZON, LOOKBACK, exante_buckets, load_cache,
                               static_conformal_cellwise)

from run_hetscore import BASE, SPLITS, fit_scale_model, load_series, trailing_sigma

ALPHA = 0.05


def l4big_gaps(cov: np.ndarray, buckets_full: np.ndarray):
    """L4big（组内窗口数 ≥200）组集合上的覆盖落差分布。"""
    out = []
    for bk in np.unique(buckets_full):
        if bk < 0:
            continue
        m = buckets_full == bk
        cnt = m.sum(axis=0)
        gap = np.abs((cov * m).sum(axis=0) / np.maximum(cnt, 1) - (1 - ALPHA))
        out.append(gap[cnt >= 200])
    return np.concatenate(out) if out else np.array([])


def main():
    keys = ["dataset", "backbone", "gap_mean_static", "gap_p90_static",
            "gap_max_static", "gap_mean_norm", "gap_p90_norm", "gap_max_norm",
            "n_groups_big", "r2_median", "r2_p90", "r2_gt01_share"]
    rows = []
    combos = sorted((ds, bb) for ds in SPLITS for bb in
                    ("dlinear", "patchtst", "itransformer")
                    if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    for ds, bb in combos:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        series = load_series(ds)
        splits = SPLITS[ds]
        y_true, y_pred = cache["y_true"], cache["y_pred"]
        yct, ycp = cache["y_cal_true"], cache["y_cal_pred"]
        cal_lo, cal_hi = splits["cal"]
        ws_cal = np.arange(cal_lo + LOOKBACK, cal_hi - HORIZON + 1)

        # static
        cal_scores = cal_scores_from_cache(cache, series, splits)
        lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, ALPHA)
        cov_s = (y_true >= lo) & (y_true <= hi)

        # hetnorm v2（与 run_hetscore 完全同口径）
        sig_in_cal = trailing_sigma(series, ws_cal)
        sig_in_te = trailing_sigma(series, cache["win_start"])
        res_cal = np.abs(yct - ycp)
        a, b = fit_scale_model(sig_in_cal, res_cal)
        sig_raw_cal = a[None] + b[None] * sig_in_cal[:, :, None]
        sig_te = np.maximum(a[None] + b[None] * sig_in_te[:, :, None],
                            np.quantile(sig_raw_cal, 0.10, axis=0)[None])
        s_cal = res_cal / np.maximum(sig_raw_cal, 1e-8)
        n = s_cal.shape[0]
        k = min(int(np.ceil((n + 1) * (1 - ALPHA))), n)
        q = np.sort(s_cal, axis=0)[k - 1]
        cov_n = np.abs(y_true - y_pred) <= q[None] * sig_te

        # R²（逐 (c,h)，cal 段 |resid| ~ a + b·σ_in）
        xm = sig_in_cal.mean(axis=0)
        r2_num = np.zeros(a.shape)
        r2_den = np.zeros(a.shape)
        for h in range(a.shape[1]):
            r = res_cal[:, :, h].astype(np.float64)
            pred = a[None, :, h] + b[None, :, h] * sig_in_cal
            r2_num[:, h] = ((r - pred) ** 2).sum(axis=0)
            r2_den[:, h] = ((r - r.mean(axis=0)) ** 2).sum(axis=0)
        r2 = np.where(r2_den > 1e-12, 1 - r2_num / np.maximum(r2_den, 1e-12), np.nan)

        buckets_full = np.repeat(
            exante_buckets(series, cache["win_start"], splits=splits)[:, :, None],
            HORIZON, axis=2)
        g_s, g_n = l4big_gaps(cov_s, buckets_full), l4big_gaps(cov_n, buckets_full)
        rows.append(dict(
            dataset=ds.upper(), backbone=bb,
            gap_mean_static=round(float(g_s.mean()), 4),
            gap_p90_static=round(float(np.quantile(g_s, 0.9)), 4),
            gap_max_static=round(float(g_s.max()), 4),
            gap_mean_norm=round(float(g_n.mean()), 4),
            gap_p90_norm=round(float(np.quantile(g_n, 0.9)), 4),
            gap_max_norm=round(float(g_n.max()), 4),
            n_groups_big=int(g_s.size),
            r2_median=round(float(np.nanmedian(r2)), 4),
            r2_p90=round(float(np.nanquantile(r2, 0.9)), 4),
            r2_gt01_share=round(float(np.nanmean(r2 > 0.1)), 3)))
        r = rows[-1]
        print(f"[{ds}_{bb}] static mean/p90/max={r['gap_mean_static']}/{r['gap_p90_static']}"
              f"/{r['gap_max_static']} | norm={r['gap_mean_norm']}/{r['gap_p90_norm']}"
              f"/{r['gap_max_norm']} | R2 med/p90={r['r2_median']}/{r['r2_p90']}", flush=True)

    path = os.path.join(BASE, "results", "gap_p90_check.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved:", path, flush=True)


if __name__ == "__main__":
    main()
