"""第 12 轮评审 §二：σ̂（v2）单元内离散 p90/p10 快速核对。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cp_audit.protocol import HORIZON, LOOKBACK, load_cache

from run_hetscore import BASE, SPLITS, fit_scale_model, load_series, trailing_sigma

COMBOS = ["etth1_dlinear", "etth1_patchtst", "etth2_dlinear", "ettm2_dlinear",
          "electricity_dlinear", "traffic_dlinear", "traffic_itransformer"]

for key in COMBOS:
    ds, bb = key.rsplit("_", 1)
    cache = load_cache(os.path.join(BASE, "cache", f"{key}.npz"))
    series = load_series(ds)
    splits = SPLITS[ds]
    yct, ycp = cache["y_cal_true"], cache["y_cal_pred"]
    cal_lo, cal_hi = splits["cal"]
    ws_cal = np.arange(cal_lo + LOOKBACK, cal_hi - HORIZON + 1)
    sig_in_cal = trailing_sigma(series, ws_cal)
    res_cal = np.abs(yct - ycp)
    a, b = fit_scale_model(sig_in_cal, res_cal)
    sig_raw = a[None] + b[None] * sig_in_cal[:, :, None]
    floor = np.quantile(sig_raw, 0.10, axis=0)
    sig = np.maximum(sig_raw, floor[None])
    lo = np.quantile(sig, 0.10, axis=0)
    hi = np.quantile(sig, 0.90, axis=0)
    disp = hi / np.maximum(lo, 1e-12)
    print(f"[{key}] sigma p90/p10 median={np.median(disp):.2f}", flush=True)
