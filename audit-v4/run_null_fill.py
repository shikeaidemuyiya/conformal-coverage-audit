"""补齐零带矩阵缺口（第 9 轮评审 §2.3 + 组合计数）：
ETTh1 dlinear/patchtst、Electricity itransformer → 各三档块长，M=200。
追加到 null_band_robust.csv。
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.null_band import null_and_significance
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, load_cache)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}
KEYS = ["dataset", "backbone", "block", "alpha", "level", "obs", "null_mean",
        "null_q95", "null_max", "n_groups", "min_group_n", "max_group_n",
        "n_sig_fdr"]
COMBOS = [("etth1", "itransformer"), ("etth2", "itransformer"),
          ("ettm1", "itransformer"), ("ettm2", "itransformer")]


def load_series(ds):
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    from cp_audit.protocol import load_ett
    return load_ett(path)


def main():
    out = []
    for ds, bb in COMBOS:
        series = load_series(ds)
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        for block in (48, 96, 384):
            rows = null_and_significance(cache, series, SPLITS[ds],
                                         [0.20, 0.10, 0.05], M=200, block=block)
            for r in rows:
                r.update(dataset=ds.upper(), backbone=bb, block=block)
            out += [{k: r.get(k, "") for k in KEYS} for r in rows]
            line = " ".join(
                f"{r['level']}:{r['obs']:.3f}/{r['null_q95']:.3f}"
                + ("(超)" if r["obs"] > r["null_q95"] else "(带内)")
                for r in rows if r["alpha"] == 0.05)
            print(f"[{ds}_{bb}] block={block} 95% {line}", flush=True)

    path = os.path.join(BASE, "results", "null_band_robust.csv")
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=KEYS).writerows(out)
    print("appended:", path)


if __name__ == "__main__":
    main()
