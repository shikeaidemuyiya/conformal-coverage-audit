"""桶级覆盖核查（第 10 轮评审 §三"留住失效搬家"）：hetnorm v2（拟合 σ̂ + 下截断）
的 95% 带，逐 ex-ante 桶的单元级覆盖均值——检查低波动桶是否仍塌、失效是否从
通道层搬到桶层。对照 static 同口径。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cp_audit.protocol import (HORIZON, LOOKBACK, exante_buckets, load_cache)

from run_hetscore import ALPHAS, BASE, SPLITS, fit_scale_model, load_series, trailing_sigma

COMBOS = ["etth1_dlinear", "etth2_dlinear", "ettm1_dlinear", "ettm2_dlinear",
          "electricity_dlinear", "electricity_itransformer",
          "traffic_dlinear", "traffic_itransformer"]
ALPHA = 0.05


def main():
    for key in COMBOS:
        ds, bb = key.rsplit("_", 1)
        cache = load_cache(os.path.join(BASE, "cache", f"{key}.npz"))
        series = load_series(ds)
        splits = SPLITS[ds]
        y_true, y_pred = cache["y_true"], cache["y_pred"]
        yct, ycp = cache["y_cal_true"], cache["y_cal_pred"]
        cal_lo, cal_hi = splits["cal"]
        ws_cal = np.arange(cal_lo + LOOKBACK, cal_hi - HORIZON + 1)
        sig_in_cal = trailing_sigma(series, ws_cal)
        sig_in_te = trailing_sigma(series, cache["win_start"])
        res_cal = np.abs(yct - ycp)
        a, b = fit_scale_model(sig_in_cal, res_cal)
        sig_raw_cal = a[None] + b[None] * sig_in_cal[:, :, None]
        sig_te = np.maximum(a[None] + b[None] * sig_in_te[:, :, None],
                            np.quantile(sig_raw_cal, 0.10, axis=0)[None])
        s_cal = res_cal / np.maximum(sig_raw_cal, 1e-8)
        n = s_cal.shape[0]
        k = min(int(np.ceil((n + 1) * (1 - ALPHA))), n)
        q = np.sort(s_cal, axis=0)[k - 1]
        res = np.abs(y_true - y_pred)
        cov = res <= q[None] * sig_te
        bks = exante_buckets(series, cache["win_start"], splits=splits)
        bf = np.repeat(bks[:, :, None], HORIZON, axis=2)
        line = []
        for bk in np.unique(bf):
            if bk < 0:
                continue
            m = bf == bk
            c = float(cov[m].mean())
            line.append(f"桶{int(bk)}:{c:.3f}")
        print(f"[{key}] static-norm 桶覆盖: " + " ".join(line), flush=True)


if __name__ == "__main__":
    main()
