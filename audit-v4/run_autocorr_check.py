"""块长依据表（第 8 轮评审 §2 / 第 0 步）：covered 序列的积分自相关时间（IACT）。

对每 (数据集, 骨干) 的 static-95% covered 序列（每 (c,h) 单元一条，二值）：
  IACT = 1 + 2·Σρ(k)（Geyer 初始正对求和，K≤N/4）
分别在校准段（cal covered）与测试段（test covered）计算。
判读：块长 48 必须同时覆盖两段的 IACT；测试段 IACT > 48 的数据集，
其零带需按更大块重算（评审：这可能是唯一能推翻结论的统计前提）。
输出 results/autocorr_block.csv + 控制台表。
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.protocol import load_cache, static_conformal_cellwise

BASE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05


def iact_per_cell(cov: np.ndarray, kmax: int | None = None) -> np.ndarray:
    """cov: (N, M) 二值 → 每列 IACT（Geyer 初始正对和）。返回 (M,)。"""
    x = cov.astype(np.float64)
    n = x.shape[0]
    if kmax is None:
        kmax = n // 4
    xc = x - x.mean(axis=0, keepdims=True)
    # FFT 自协方差（逐列）
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(xc, n=nfft, axis=0)
    acov = np.fft.irfft(fx * np.conj(fx), n=nfft, axis=0)[:kmax + 1].real
    acov /= n
    var = acov[0]
    var[var <= 0] = np.nan
    rho = acov / var[None, :]  # (kmax+1, M)
    # Geyer：成对求和 Γ_m = ρ(2m)+ρ(2m+1)，累加至首个非正对
    iact = np.ones(x.shape[1])
    for m in range(0, (kmax) // 2):
        pair = rho[2 * m + 1] + rho[2 * m + 2]
        ok = (pair > 0) & np.isfinite(pair)
        iact += 2 * np.where(ok, pair, 0.0)
        if not ok.any():
            break
    return iact


def summarize(tag: str, seg: str, cov: np.ndarray) -> list[dict]:
    cov = cov.reshape(cov.shape[0], -1)  # (N, C*H)
    t = iact_per_cell(cov)
    t = t[np.isfinite(t)]
    q = np.quantile(t, [0.5, 0.95])
    return [{"dataset": tag.split("_")[0], "backbone": tag.split("_", 1)[1],
             "segment": seg, "n_cells": len(t),
             "iact_median": round(float(q[0]), 1),
             "iact_p95": round(float(q[1]), 1),
             "iact_max": round(float(t.max()), 1)}]


def main():
    combos = sorted((ds, bb) for ds in
                    ("etth1", "etth2", "ettm1", "ettm2", "electricity")
                    for bb in ("dlinear", "patchtst", "itransformer")
                    if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    rows = []
    for ds, bb in combos:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        cs = np.abs(cache["y_cal_true"] - cache["y_cal_pred"])
        q = np.sort(cs, axis=0)[int(np.ceil((cs.shape[0] + 1) * (1 - ALPHA))) - 1]
        cov_cal = np.abs(cache["y_cal_true"] - cache["y_cal_pred"]) <= q[None]
        cov_te = np.abs(cache["y_true"] - cache["y_pred"]) <= q[None]
        rows += summarize(f"{ds}_{bb}", "cal", cov_cal)
        rows += summarize(f"{ds}_{bb}", "test", cov_te)
        print(f"[{ds}_{bb}] cal med={rows[-2]['iact_median']} p95={rows[-2]['iact_p95']} "
              f"max={rows[-2]['iact_max']} | test med={rows[-1]['iact_median']} "
              f"p95={rows[-1]['iact_p95']} max={rows[-1]['iact_max']}", flush=True)

    path = os.path.join(BASE, "results", "autocorr_block.csv")
    keys = ["dataset", "backbone", "segment", "n_cells", "iact_median",
            "iact_p95", "iact_max"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved:", path)


if __name__ == "__main__":
    main()
