"""L4 桶边界的池化口径 sensitivity（第 13 轮评审 §3.2）。

协议默认的桶边界是"训练段 trailing-48 std 全通道池化后取分位数"，
因此桶号与通道尺度强相关（results/l4_group_coverage.csv：ρ(std, 平均桶号)=+0.88~+1.00，
Electricity 每单元可判定桶数中位数 = 1 ⟹ L4big 在某些组合上退化成 L3）。

本脚本做一次 static-95% 的并排对照：池化边界 vs 逐通道边界（各自训练段分位数）。
若逐通道边界下 L4big 与池化口径接近，说明池化没有制造也没有抹掉这一层的落差；
若差别很大，则 L4 的结论必须按口径分开陈述。

输出：results/l4_band_sensitivity.csv
用法：python probe_band_sensitivity.py [--combos ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ALPHAS, cal_scores_from_cache
from cp_audit.metrics import coverage_gap_ladder
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS, ETTM2_SPLITS,
                               exante_buckets, load_cache, load_ett,
                               static_conformal_cellwise)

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
    ap.add_argument("--combos", nargs="*", default=None)
    args = ap.parse_args()
    if args.combos:
        combos = [tuple(c.split("_", 1)) for c in args.combos]
    else:
        combos = sorted((ds, bb) for ds in SPLITS for bb in
                        ("dlinear", "itransformer", "patchtst")
                        if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    alpha = ALPHAS["95"]
    rows = []
    for ds, bb in combos:
        series = load_series(ds)
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        y, yp = cache["y_true"], cache["y_pred"]
        cal = cal_scores_from_cache(cache, series, SPLITS[ds])
        lo, hi = static_conformal_cellwise(y, yp, cal, alpha)
        cov = (y >= lo) & (y <= hi)
        res = {}
        for kind, flag in (("pooled", False), ("per_channel", True)):
            bk = np.repeat(exante_buckets(series, cache["win_start"], splits=SPLITS[ds],
                                          per_channel=flag)[:, :, None],
                           y.shape[2], axis=2)
            lad = coverage_gap_ladder(cov, buckets=bk, alpha=alpha, l4_min_n=200)
            res[kind] = (lad["L4big"], lad["L4shape"])
        rows.append(dict(dataset=ds.upper(), backbone=bb,
                         L4big_pooled=round(res["pooled"][0], 4),
                         L4big_perchannel=round(res["per_channel"][0], 4),
                         shape_pooled=round(res["pooled"][1], 4),
                         shape_perchannel=round(res["per_channel"][1], 4)))
        print(f"[{ds}_{bb}] L4big pooled {res['pooled'][0]:.4f} → per-channel "
              f"{res['per_channel'][0]:.4f} | shape {res['pooled'][1]:.4f} → "
              f"{res['per_channel'][1]:.4f}", flush=True)
    out = os.path.join(BASE, "results", "l4_band_sensitivity.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
