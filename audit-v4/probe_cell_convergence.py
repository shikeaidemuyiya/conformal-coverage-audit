"""单元级收敛诊断：ACI 与分位数跟踪在"每个 (c,h) 单元自身覆盖率"上的差别。

ACI 与 QT 都在线、都只吃 err_t，但 ACI 的增益在 α 空间（经校准分位数映射后才落到
分数空间），QT 的增益按构造是各自 q̂ 的固定比例。若 ACI 的单元覆盖率离散度不降反升，
而 QT 降到网格分辨率量级，则"ACI 修不动最差单元"是参数化问题，不是在线校正的上限。

输出：results/cell_convergence.csv
用法：python probe_cell_convergence.py [--combos ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ACI_BUFFER, ALPHAS, cal_scores_from_cache
from cp_audit.metrics import coverage_gap_ladder
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS, ETTM2_SPLITS,
                               aci_cellwise, exante_buckets, load_cache, load_ett,
                               pi_cellwise, qt_cellwise, static_conformal_cellwise)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}


def load_series(ds):
    if ds == "traffic":
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="*",
                    default=["etth1_dlinear", "etth1_itransformer", "etth2_dlinear",
                             "ettm1_dlinear", "ettm2_dlinear", "electricity_dlinear",
                             "traffic_dlinear"])
    args = ap.parse_args()
    alpha = ALPHAS["95"]
    rows = []
    for combo in args.combos:
        ds, bb = combo.split("_", 1)
        series = load_series(ds)
        cache = load_cache(os.path.join(BASE, "cache", f"{combo}.npz"))
        y, yp = cache["y_true"], cache["y_pred"]
        cal = cal_scores_from_cache(cache, series, SPLITS[ds])
        bk = np.repeat(exante_buckets(series, cache["win_start"], splits=SPLITS[ds])[:, :, None],
                       y.shape[2], axis=2)
        runs = [("static", static_conformal_cellwise(y, yp, cal, alpha)),
                ("aci.01", aci_cellwise(y, yp, cal, alpha, 0.01, ACI_BUFFER)[:2]),
                ("qt.05", qt_cellwise(y, yp, cal, alpha, 0.05)[:2]),
                ("pi.05", pi_cellwise(y, yp, cal, alpha, 0.05)[:2])]
        for name, (lo, hi) in runs:
            cov = (y >= lo) & (y <= hi)
            cell = cov.mean(axis=0)
            lad = coverage_gap_ladder(cov, buckets=bk, alpha=alpha, l4_min_n=200)
            rows.append(dict(combo=combo, method=name,
                             cell_p5=round(float(np.percentile(cell, 5)), 4),
                             cell_p50=round(float(np.percentile(cell, 50)), 4),
                             cell_p95=round(float(np.percentile(cell, 95)), 4),
                             cell_std=round(float(cell.std()), 4),
                             frac_gt_098=round(float((cell > 0.98).mean()), 3),
                             frac_lt_085=round(float((cell < 0.85).mean()), 3),
                             L3=round(float(lad["L3"]), 4),
                             L4big=round(float(lad["L4big"]), 4),
                             L4shape=round(float(lad["L4shape"]), 4)))
            print(f"[{combo}] {name:<7} cell p5/50/95="
                  f"{rows[-1]['cell_p5']:.3f}/{rows[-1]['cell_p50']:.3f}/{rows[-1]['cell_p95']:.3f} "
                  f"std={rows[-1]['cell_std']:.4f} L3={rows[-1]['L3']:.4f} "
                  f"L4big={rows[-1]['L4big']:.4f} shape={rows[-1]['L4shape']:.4f}", flush=True)
    out = os.path.join(BASE, "results", "cell_convergence.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(out):
        old = pd.read_csv(out, encoding="utf-8-sig")
        old = old[~old["combo"].isin(new["combo"].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["combo", "method"]).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
