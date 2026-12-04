import os
import sys

import numpy as np

sys.path.insert(0, r"D:\1MW\TRAE\sci2\audit-v4")
from cp_audit.analysis import cal_scores_from_cache
from cp_audit.protocol import (ETTM2_SPLITS, HORIZON, exante_buckets,
                               load_cache, load_ett, static_conformal_cellwise)

BASE = r"D:\1MW\TRAE\sci2\audit-v4"
cache = load_cache(os.path.join(BASE, "cache", "ettm2_dlinear.npz"))
series = load_ett(os.path.join(BASE, "data", "ETTm2.csv"))
y_true, y_pred = cache["y_true"], cache["y_pred"]
print("win_start count", cache["win_start"].shape[0], "y_true N", y_true.shape[0])
cal_scores = cal_scores_from_cache(cache, series, ETTM2_SPLITS)
lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, 0.05)
cov = (y_true >= lo) & (y_true <= hi)
print("marg", round(float(cov.mean()), 4))
b = exante_buckets(series, cache["win_start"], splits=ETTM2_SPLITS)
print("bucket counts", np.unique(b, return_counts=True)[1])
bf = np.repeat(b[:, :, None], HORIZON, axis=2)
for bk in np.unique(bf):
    m = bf == bk
    cnt = m.sum(axis=0)
    gm = np.abs((cov * m).sum(axis=0) / cnt - 0.95)
    big = cnt >= 200
    mx = float(gm[big].max()) if big.any() else float("nan")
    print(f"bucket {bk}: min={cnt.min()} max={cnt.max()} "
          f"maxgap(n>=200)={mx:.4f} allgroupmax={float(gm.max()):.4f}")
