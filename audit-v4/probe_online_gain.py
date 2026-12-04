"""探针：在线第二族（QT / PI）的增益-行为曲线，用于在正式跑批前定"主档"。

只跑 95% 档、只跑指定组合；不改任何结果文件。
用法：python probe_online_gain.py --combos etth1_dlinear ettm2_dlinear
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ALPHAS, ACI_BUFFER, cal_scores_from_cache
from cp_audit.metrics import coverage_gap_ladder
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, exante_buckets, load_cache, load_ett,
                               aci_cellwise, pi_cellwise, qt_cellwise,
                               static_conformal_cellwise)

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


def load_series(ds):
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    if ds == "traffic":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="*", default=["etth1_dlinear", "ettm2_dlinear"])
    ap.add_argument("--gains", nargs="*", type=float,
                    default=[0.005, 0.01, 0.05, 0.2, 0.5])
    args = ap.parse_args()
    alpha = ALPHAS["95"]
    for combo in args.combos:
        ds, bb = combo.split("_", 1)
        splits = SPLITS[ds]
        series = load_series(ds)
        cache = load_cache(os.path.join(BASE, "cache", f"{combo}.npz"))
        y_true, y_pred = cache["y_true"], cache["y_pred"]
        cal = cal_scores_from_cache(cache, series, splits)
        buckets = np.repeat(exante_buckets(series, cache["win_start"], splits=splits)[:, :, None],
                            y_true.shape[2], axis=2)
        print(f"\n=== {combo}  N={y_true.shape[0]} ===")
        t0 = time.time()
        lo, hi = static_conformal_cellwise(y_true, y_pred, cal, alpha)
        cov = (y_true >= lo) & (y_true <= hi)
        lad = coverage_gap_ladder(cov, buckets=buckets, alpha=alpha, l4_min_n=200)
        print(f"static           marg={cov.mean():.4f} L3={lad['L3']:.4f} "
              f"L4big={lad['L4big']:.4f} w={np.mean(hi - lo):.3f}")
        lo_a, hi_a, info = aci_cellwise(y_true, y_pred, cal, alpha, gamma=0.01,
                                       buffer=ACI_BUFFER)
        cov_a = (y_true >= lo_a) & (y_true <= hi_a)
        lad_a = coverage_gap_ladder(cov_a, buckets=buckets, alpha=alpha, l4_min_n=200)
        print(f"aci g=0.01       marg={cov_a.mean():.4f} L3={lad_a['L3']:.4f} "
              f"L4big={lad_a['L4big']:.4f} w={np.mean(hi_a - lo_a):.3f} "
              f"触底={info['floor_hit_rate']:.3f}")
        for meth, fn in (("qt", qt_cellwise), ("pi", pi_cellwise)):
            for g in args.gains:
                lo_o, hi_o, info_o = fn(y_true, y_pred, cal, alpha, gain=g)
                cov_o = (y_true >= lo_o) & (y_true <= hi_o)
                lad_o = coverage_gap_ladder(cov_o, buckets=buckets, alpha=alpha,
                                            l4_min_n=200)
                print(f"{meth} g={g:<6}      marg={cov_o.mean():.4f} "
                      f"L3={lad_o['L3']:.4f} L4big={lad_o['L4big']:.4f} "
                      f"w={np.mean(hi_o - lo_o):.3f} 上钳={info_o['clip_hi_rate']:.3f}")
        print(f"[{combo}] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
