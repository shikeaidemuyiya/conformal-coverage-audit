"""第 15 轮评审 A/B/C 三合一探针：衰减增益权衡前沿 + 96 窗块层 + 宽度稳定性键。

对 16 组合 × 方法 {static, aci.01, qt.05, qt.20, qtd(β=0.3), qtd(β=0.5)} 计算：
  L3                整段最差单元覆盖落差
  L4big             (c,h,band) 组 n>=200 最差落差（exante_buckets，与 ladder 同口径）
  L4block384/96     最差连续 384/96 窗块的单元覆盖落差（描述性，无零带）
  width_mean/CV     测试段半宽均值 / 单元内变异系数（p50 over cells）
  p99p50 / p1p50    单元内半宽分位比（p50 over cells）
  winkler           测试段 Winkler 分数
  cal_cv            校准段重放同一控制器的宽度 CV（部署前可算）
  test_cv           测试段宽度 CV（与 cal_cv 构成 B 的 rank-transfer 对）

衰减增益定义：η_t = gain·q̂·(t+1)^{−β}，β=0 即常数增益（必须逐位复现 qt_cellwise）。
输出：results/decay_front.csv, results/width_stability_key.csv
用法：python probe_decay_front.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ACI_BUFFER, ALPHAS, cal_scores_from_cache
from cp_audit.metrics import winkler
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS, ETTM2_SPLITS,
                               aci_cellwise, exante_buckets, load_cache, load_ett,
                               qt_cellwise, static_conformal_cellwise, cell_quantiles)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv",
        "traffic": "traffic.csv"}
COMBOS = [f"{ds}_{bb}" for ds in ["etth1", "etth2", "ettm1", "ettm2"]
          for bb in ["dlinear", "patchtst", "itransformer"]] + \
         ["electricity_dlinear", "electricity_itransformer",
          "traffic_dlinear", "traffic_itransformer"]


def load_series(ds):
    if ds == "traffic":
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def qt_decay(y_true, y_pred, cal_scores, alpha, gain, beta, clip=20.0):
    """衰减增益 QT：η_t = gain·q̂·(t+1)^{−β}。β=0 与 qt_cellwise 逐位一致（自检见 main）。"""
    q0 = cell_quantiles(cal_scores, alpha, None)
    C, H = y_true.shape[1], y_true.shape[2]
    n = y_true.shape[0]
    q = q0.copy()
    eta0 = gain * q0
    lo_min, hi_max = q0 / clip, q0 * clip
    lo = np.empty_like(y_true)
    hi = np.empty_like(y_true)
    for t in range(n):
        lo[t] = y_pred[t] - q
        hi[t] = y_pred[t] + q
        err_t = ((y_true[t] < lo[t]) | (y_true[t] > hi[t])).astype(float)
        q = np.clip(q + eta0 * (t + 1) ** (-beta) * (err_t - alpha), lo_min, hi_max)
    return lo, hi


def block_dev(cov, block):
    n = cov.shape[0]
    nb = n // block
    if nb == 0:
        return float("nan")
    cb = cov[:nb * block].reshape(nb, block, *cov.shape[1:]).mean(axis=1)
    return float(np.abs(cb - 0.95).max())


def width_stats(lo, hi):
    w = hi - lo                      # (n,C,H) 半宽×2？——与 ladder 口径一致用半宽 (hi-lo)/2
    w = w / 2.0
    cv = w.std(axis=0) / w.mean(axis=0)
    p99 = np.percentile(w, 99, axis=0)
    p01 = np.percentile(w, 1, axis=0)
    p50 = np.percentile(w, 50, axis=0)
    return (float(np.mean(w)),
            float(np.median(cv)),
            float(np.median(p99 / p50)),
            float(np.median(p01 / p50)))


def l4big(cov, buckets, alpha, min_n=200):
    n, C, H = cov.shape
    l4 = 0.0
    for c in range(C):
        for h in range(H):
            b = buckets[:, c, h]
            for ub in np.unique(b[b >= 0]):
                idx = b == ub
                if int(idx.sum()) < min_n:
                    continue
                l4 = max(l4, abs(float(cov[idx, c, h].mean()) - (1 - alpha)))
    return l4


def main():
    alpha = ALPHAS["95"]
    out = os.path.join(BASE, "results", "decay_front.csv")
    out2 = os.path.join(BASE, "results", "width_stability_key.csv")
    done = set()
    if os.path.exists(out):
        done = set(pd.read_csv(out, encoding="utf-8-sig")["combo"].unique())
    rows, key_rows = [], []
    for combo in COMBOS:
        if combo in done:
            print(f"skip {combo} (already computed)", flush=True)
            continue
        ds, bb = combo.split("_", 1)
        series = load_series(ds)
        cache = load_cache(os.path.join(BASE, "cache", f"{combo}.npz"))
        y, yp = cache["y_true"], cache["y_pred"]
        yct, ycp = cache["y_cal_true"], cache["y_cal_pred"]
        cal = cal_scores_from_cache(cache, series, SPLITS[ds])
        bk = np.repeat(exante_buckets(series, cache["win_start"], splits=SPLITS[ds])[:, :, None],
                       y.shape[2], axis=2)
        runs = [("static", static_conformal_cellwise(y, yp, cal, alpha))]
        aci = aci_cellwise(y, yp, cal, alpha, 0.01, ACI_BUFFER)
        runs.append(("aci.01", aci[:2]))
        for g, tag in [(0.05, "qt.05"), (0.20, "qt.20")]:
            runs.append((tag, qt_cellwise(y, yp, cal, alpha, g)[:2]))
        # β=0 自检：必须与 qt.20 逐位一致
        b0 = qt_decay(y, yp, cal, alpha, 0.20, 0.0)
        ref = qt_cellwise(y, yp, cal, alpha, 0.20)[:2]
        assert np.allclose(b0[0], ref[0]) and np.allclose(b0[1], ref[1]), f"beta=0 mismatch {combo}"
        for beta, tag in [(0.3, "qtd.3"), (0.5, "qtd.5")]:
            runs.append((tag, qt_decay(y, yp, cal, alpha, 0.20, beta)))
        print(f"\n=== {combo} ===", flush=True)
        for name, (lo, hi) in runs:
            cov = (y >= lo) & (y <= hi)
            wm, cv, p99p50, p1p50 = width_stats(lo, hi)
            row = dict(combo=combo, method=name,
                       L3=round(float(np.abs(cov.mean(axis=0) - 0.95).max()), 4),
                       L4big=round(l4big(cov, bk, alpha), 4),
                       L4block384=round(block_dev(cov, 384), 4),
                       L4block96=round(block_dev(cov, 96), 4),
                       width_mean=round(wm, 4), width_cv=round(cv, 4),
                       p99p50=round(p99p50, 3), p1p50=round(p1p50, 3),
                       winkler=round(winkler(y, lo, hi, alpha), 4))
            rows.append(row)
            print("  " + "  ".join(f"{k}={v}" for k, v in row.items() if k not in ("combo", "method")),
                  flush=True)
            # B：cal 段重放（仅在线方法有意义；static 在 cal 上是常数 → CV=0）
            if name.startswith(("qt", "qtd")):
                gain, beta = {"qt.05": (0.05, 0.0), "qt.20": (0.20, 0.0),
                              "qtd.3": (0.20, 0.3), "qtd.5": (0.20, 0.5)}[name]
                lo_c, hi_c = qt_decay(yct, ycp, cal, alpha, gain, beta)
                wc = (hi_c - lo_c) / 2.0
                cal_cv = float(np.median(wc.std(axis=0) / wc.mean(axis=0)))
                key_rows.append(dict(combo=combo, method=name,
                                     cal_cv=round(cal_cv, 4), test_cv=round(cv, 4)))
        # 增量落盘
        if rows:
            new = pd.DataFrame(rows)
            if os.path.exists(out):
                old = pd.read_csv(out, encoding="utf-8-sig")
                old = old[~old["combo"].isin(new["combo"].unique())]
                new = pd.concat([old, new], ignore_index=True)
            new.sort_values(["combo", "method"]).to_csv(out, index=False, encoding="utf-8-sig")
            rows = []
        if key_rows:
            new2 = pd.DataFrame(key_rows)
            if os.path.exists(out2):
                old2 = pd.read_csv(out2, encoding="utf-8-sig")
                old2 = old2[~old2["combo"].isin(new2["combo"].unique())]
                new2 = pd.concat([old2, new2], ignore_index=True)
            new2.to_csv(out2, index=False, encoding="utf-8-sig")
            key_rows = []
    # B 的 rank-transfer 统计（每个 combo 内对在线方法排 cal_cv 与 test_cv）
    from scipy.stats import spearmanr
    df = pd.read_csv(out2, encoding="utf-8-sig")
    for combo, g in df.groupby("combo"):
        if len(g) >= 3:
            tr.append(spearmanr(g["cal_cv"], g["test_cv"]).statistic)
    tr = np.array(tr)
    print(f"\nrank-transfer(cal_cv -> test_cv): mean={tr.mean():+.3f} median={np.median(tr):+.3f} "
          f"share>0={(tr > 0).mean():.0%} n={len(tr)}")
    print("saved:", out, "and", out2)


if __name__ == "__main__":
    main()
