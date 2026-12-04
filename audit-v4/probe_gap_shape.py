"""探针：把 L4big 落差拆成"单元水平偏移"与"组内形状偏差"。

对每个可判定组 g=(c,h,b)（n≥200）：
  level(g) = |cov_g − (1−α)|            —— 现有 L4big 的定义
  shape(g) = |cov_g − cov_cell(c,h)|    —— 扣掉单元自身水平后的组内偏差
  level_cell = max_c,h |cov_cell − (1−α)|  —— 即 L3

用于回答：在线校正把 L4big 压低，是压低了"水平"还是"形状"。
用法：python probe_gap_shape.py --combos etth1_dlinear ettm2_dlinear
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ACI_BUFFER, ALPHAS, cal_scores_from_cache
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
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv",
        "traffic": "traffic.csv"}


def load_series(ds):
    path = os.path.join(BASE, "data", DATA[ds])
    if ds in ("electricity", "traffic"):
        import pandas as pd
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def decompose(cov, buckets, alpha, min_n=200):
    """返回 (L3, L4big, shape_max, n_groups_adm, units_adm_frac)。"""
    n, C, H = cov.shape
    cell = cov.mean(axis=0)  # (C,H)
    l3 = float(np.abs(cell - (1 - alpha)).max())
    l4 = 0.0
    shape = 0.0
    n_adm = 0
    units = 0
    scale = 1.0 * n * C * H
    for c in range(C):
        for h in range(H):
            b = buckets[:, c, h]
            for ub in np.unique(b[b >= 0]):
                idx = b == ub
                m = int(idx.sum())
                if m < min_n:
                    continue
                m_cov = float(cov[idx, c, h].mean())
                l4 = max(l4, abs(m_cov - (1 - alpha)))
                shape = max(shape, abs(m_cov - float(cell[c, h])))
                n_adm += 1
                units += m
    return l3, l4, shape, n_adm, units / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="*", default=["etth1_dlinear"])
    ap.add_argument("--gain", type=float, default=0.05)
    args = ap.parse_args()
    alpha = ALPHAS["95"]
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
                (f"qt{args.gain}", qt_cellwise(y, yp, cal, alpha, args.gain)[:2]),
                (f"pi{args.gain}", pi_cellwise(y, yp, cal, alpha, args.gain)[:2])]
        print(f"\n=== {combo} ===")
        print(f"{'method':<10}{'L3(level)':>10}{'L4big':>9}{'shape':>9}"
              f"{'groups':>8}{'unit%':>8}")
        for name, (lo, hi) in runs:
            cov = (y >= lo) & (y <= hi)
            l3, l4, sh, ng, uf = decompose(cov, bk, alpha)
            print(f"{name:<10}{l3:>10.4f}{l4:>9.4f}{sh:>9.4f}{ng:>8d}{uf:>8.1%}")


if __name__ == "__main__":
    main()
