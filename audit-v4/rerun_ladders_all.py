"""重算全部 ladder CSV（新增 L4big / L4shape / QT / PI 列；第 13 轮评审 §2）。

只读缓存、不重训任何骨干：静态、ACI、QT、PI 全部是 posthoc，共用同一份 npz。
用法：python rerun_ladders_all.py [--combos etth1_dlinear ...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import analyze_cache
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, load_cache, load_ett)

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
                        ("dlinear", "patchtst", "itransformer")
                        if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    for ds, bb in combos:
        t0 = time.time()
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        series = load_series(ds)
        analyze_cache(cache, series, SPLITS[ds], f"{ds}_{bb}",
                      os.path.join(BASE, "results"), verbose=False)
        print(f"[{ds}_{bb}] ladder rewritten ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
