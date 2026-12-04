"""iTransformer × Electricity（评审 §5.1：堵住"高维结论只是 DLinear 容量问题"）。"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import analyze_cache
from cp_audit.itransformer import ITransformerBackbone

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(BASE, "cache", "electricity_itransformer.npz")
SPLITS = {"train": (0, 18412), "cal": (18412, 21444), "test": (21444, 26304)}
LOOKBACK = HORIZON = 96


def main():
    series = pd.read_csv(os.path.join(BASE, "data", "electricity.csv")
                         ).drop(columns=["date"]).to_numpy(dtype=np.float32)
    print("electricity:", series.shape, flush=True)

    if os.path.exists(CACHE_PATH):
        z = np.load(CACHE_PATH)
        cache = {k: z[k] for k in z.files}
        print("cache hit", flush=True)
    else:
        from cp_audit.protocol import make_windows
        Xtr, Ytr = make_windows(series, *SPLITS["train"], LOOKBACK, HORIZON)
        Xcal, Ycal = make_windows(series, *SPLITS["cal"], LOOKBACK, HORIZON)
        Xte, Yte = make_windows(series, *SPLITS["test"], LOOKBACK, HORIZON)
        t0 = time.time()
        bb = ITransformerBackbone(lookback=LOOKBACK, horizon=HORIZON)
        bb.epochs = 15
        bb.fit(Xtr, Ytr)
        print(f"trained in {time.time() - t0:.0f}s", flush=True)
        pcal = bb.predict(Xcal)
        pred = bb.predict(Xte)
        win_start = np.arange(SPLITS["test"][0] + LOOKBACK,
                              SPLITS["test"][1] - HORIZON + 1)
        cache = {"y_true": Yte.transpose(0, 2, 1).astype(np.float32),
                 "y_pred": pred.transpose(0, 2, 1).astype(np.float32),
                 "y_cal_true": Ycal.transpose(0, 2, 1).astype(np.float32),
                 "y_cal_pred": pcal.transpose(0, 2, 1).astype(np.float32),
                 "win_start": win_start}
        np.savez_compressed(CACHE_PATH, **cache)
        del Xtr, Ytr, Xcal, Ycal, Xte, Yte, bb

    rows = analyze_cache(cache, series, SPLITS, "electricity_itransformer",
                         os.path.join(BASE, "results"))
    print("\n=== electricity itransformer 95% ===", flush=True)
    for r in rows:
        if r["level"] == "95":
            g = f" γ={r['gamma']}" if r["method"] == "aci" else ""
            print(f"{r['method']}{g:<6} marg={r['marg']:.3f} L1={r['L1']:.3f} "
                  f"L2={r['L2']:.3f} L3={r['L3']:.3f} L4={r['L4']:.3f} joint={r['joint']}",
                  flush=True)


if __name__ == "__main__":
    main()
