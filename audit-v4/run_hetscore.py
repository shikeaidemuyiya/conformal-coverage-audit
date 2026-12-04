"""异方差感知分数基线 v2（第 9 轮评审第 1 步 + 第 10 轮评审 §三 修复）。

v1 的问题（第 10 轮评审复核）：σ̂ = 输入窗末 48 点 std，ETT 的 LUFL/LULL 有长平台段，
48 点全等时 std=0 触底 EPS=1e-3，s = |y−ŷ|/σ̂ 被放大近千倍 → q̂ 爆炸 → 同一单元宽度
在"极小"与"极大"间摆动（marg 0.884 + width 61× + L4big 0.871 同时出现）。坏实现
不能用来否定分数类别。

v2（本版）：
  1. σ̂ 不再用输入窗 std 代用品，而是**在 cal 段残差上拟合的线性尺度模型**：
     逐 (c,h) 拟合 |resid_cal| = a + b·σ_in（σ_in 仍是 trailing-48 std，但只是
     特征不是尺度本身）；b 截断为 ≥0（尺度随输入波动不减），a ≥ 1e-8。
  2. 通道级下截断：floor = σ̂_model 在 cal 段的 10% 分位（逐 (c,h)），
     σ̂ = max(a + b·σ_in, floor)。同时记录**截断前**的宽度分位作对照。
  3. 报宽度分位 p50/p90/p95（均值被爆炸单元绑架，不再单独作证据）。

区间 = ŷ ± q_{c,h}·σ̂(w,c,h)，q 来自 cal 段归一化分数的 split conformal。
全部 posthoc（同一份 cache，不重训骨干）。

输出：results/{ds}_{bb}_hetnorm_ladder.csv（method=static-norm，3 水平）。
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.metrics import coverage_gap_ladder
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, HORIZON, LOOKBACK, exante_buckets,
                               load_cache)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv",
        "traffic": None}
ALPHAS = {"80": 0.20, "90": 0.10, "95": 0.05}
FLOOR_Q = 0.10  # σ̂ 下截断分位（逐 (c,h)，取 cal 段 σ̂_model 的 10% 分位）
EPS = 1e-8


def load_series(ds):
    if DATA[ds] is None:
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    from cp_audit.protocol import load_ett
    return load_ett(path)


def trailing_sigma(series: np.ndarray, win_start: np.ndarray) -> np.ndarray:
    """每 (窗口, 通道) 的输入窗末 48 点 std → (N, C) float32。

    cache 的 win_start = 目标起点（= make_windows 窗口起点 + LOOKBACK），
    故 σ̂ = std(series[s-48 : s])，与 exante_buckets 的 trailing-48 完全同一定义。
    仅作为尺度模型的**特征**，不再直接当尺度用。
    """
    C = series.shape[1]
    out = np.empty((win_start.size, C), dtype=np.float32)
    for i, s in enumerate(win_start):
        seg = series[max(0, s - 48):s]
        out[i] = np.std(seg, axis=0)
    return np.maximum(out, EPS).astype(np.float32)


def fit_scale_model(sig_in: np.ndarray, res: np.ndarray):
    """逐 (c,h) 拟合 |resid| = a + b·σ_in（OLS；b 截断 ≥0，a ≥ EPS）。

    sig_in: (N, C) float32；res: (N, C, H) float32 → (a, b)：(C, H) float64。
    """
    xm = sig_in.mean(axis=0)                          # (C,)
    xd = sig_in - xm[None, :]                         # (N, C)
    ym = res.mean(axis=0)                             # (C, H)
    varx = (xd * xd).sum(axis=0)                      # (C,)
    covxy = np.empty(ym.shape, dtype=np.float64)
    for h in range(ym.shape[1]):                      # 逐 h 算协方差，省内存
        covxy[:, h] = (xd * (res[:, :, h] - ym[None, :, h])).sum(axis=0)
    b = np.where(varx[:, None] > 1e-12,
                 covxy / np.maximum(varx, 1e-12)[:, None], 0.0)
    b = np.maximum(b, 0.0)
    a = np.maximum(ym - b * xm[:, None], EPS)
    return a, b


def hetnorm_ladder(cache: dict, series: np.ndarray, splits: dict) -> list[dict]:
    y_true, y_pred = cache["y_true"], cache["y_pred"]          # (N, C, H)
    yct, ycp = cache["y_cal_true"], cache["y_cal_pred"]        # (Ncal, C, H)
    cal_lo, cal_hi = splits["cal"]

    ws_cal = np.arange(cal_lo + LOOKBACK, cal_hi - HORIZON + 1)
    sig_in_cal = trailing_sigma(series, ws_cal)                # (Ncal, C)
    sig_in_te = trailing_sigma(series, cache["win_start"])     # (N, C)
    assert sig_in_cal.shape[0] == yct.shape[0] and sig_in_te.shape[0] == y_true.shape[0], (
        sig_in_cal.shape, sig_in_te.shape, yct.shape, y_true.shape)

    res_cal = np.abs(yct - ycp)                                # (Ncal, C, H)
    a, b = fit_scale_model(sig_in_cal, res_cal)                # (C, H)

    sig_raw_cal = a[None] + b[None] * sig_in_cal[:, :, None]   # (Ncal, C, H)
    sig_raw_te = a[None] + b[None] * sig_in_te[:, :, None]     # (N, C, H)
    floor = np.quantile(sig_raw_cal, FLOOR_Q, axis=0)          # (C, H)
    sig_cal = np.maximum(sig_raw_cal, floor[None])
    sig_te = np.maximum(sig_raw_te, floor[None])

    s_cal = res_cal / sig_cal                                  # (Ncal, C, H)
    s_raw_cal = res_cal / np.maximum(sig_raw_cal, EPS)         # 截断前对照
    buckets_full = np.repeat(
        exante_buckets(series, cache["win_start"], splits=splits)[:, :, None],
        HORIZON, axis=2)

    from cp_audit.metrics import joint_coverage, winkler
    rows = []
    s_sorted = np.sort(s_cal, axis=0)
    s_raw_sorted = np.sort(s_raw_cal, axis=0)
    del s_raw_cal
    n = s_cal.shape[0]
    res = np.abs(y_true - y_pred)                              # (N, C, H)
    for lname, alpha in ALPHAS.items():
        k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
        q = s_sorted[k - 1]                                    # (C, H)
        band = q[None] * sig_te                                # (N, C, H)
        lo = y_pred - band
        hi = y_pred + band
        cov = res <= band
        lad = coverage_gap_ladder(cov, buckets=buckets_full, alpha=alpha,
                                  l4_min_n=200)
        # 截断前对照：q_raw 来自未截断 σ̂ 的归一化分数，宽度只报分位
        q_raw = s_raw_sorted[k - 1]
        band_raw = q_raw[None] * sig_raw_te
        w_raw = 2 * band_raw
        del band_raw
        w = 2 * band
        rows.append(dict(
            method="static-norm", gamma="", level=lname,
            grain="cell (c,h), score |y-yp|/sig, sig=a+b*sig_in fitted on cal "
                  "+ floor p10(cal)",
            marg=round(float(cov.mean()), 4),
            **{kk: round(v, 4) for kk, v in lad.items()},
            joint=round(joint_coverage(cov), 4),
            winkler=round(winkler(y_true, lo, hi, alpha), 2),
            width=round(float(w.mean()), 3),
            width_p50=round(float(np.quantile(w, 0.50)), 3),
            width_p90=round(float(np.quantile(w, 0.90)), 3),
            width_p95=round(float(np.quantile(w, 0.95)), 3),
            width_raw_p50=round(float(np.quantile(w_raw, 0.50)), 3),
            width_raw_p95=round(float(np.quantile(w_raw, 0.95)), 3)))
        del w, band, lo, hi, cov
    return rows


def main():
    keys = ["method", "gamma", "level", "grain", "marg", "L0", "L1", "L2", "L3",
            "L4", "L4big", "joint", "winkler", "width", "width_p50", "width_p90",
            "width_p95", "width_raw_p50", "width_raw_p95"]
    combos = sorted((ds, bb) for ds in SPLITS for bb in
                    ("dlinear", "patchtst", "itransformer")
                    if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    for ds, bb in combos:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        series = load_series(ds)
        rows = hetnorm_ladder(cache, series, SPLITS[ds])
        path = os.path.join(BASE, "results", f"{ds}_{bb}_hetnorm_ladder.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(rows)
        r95 = [r for r in rows if r["level"] == "95"][0]
        print(f"[{ds}_{bb}] 95 static-norm marg={r95['marg']} "
              f"L3={r95['L3']} L4big={r95['L4big']} "
              f"w_p50={r95['width_p50']} w_p95={r95['width_p95']} "
              f"(raw p50/p95: {r95['width_raw_p50']}/{r95['width_raw_p95']})", flush=True)


if __name__ == "__main__":
    main()
