"""在线校正的代价：区间本身的稳定性（第 13 轮评审 §2 追问的另一面）。

分位数跟踪把"整段平均覆盖率"钉在名义值，但 q_t 是一步一走的随机游走：
每个窗口的半宽都在变。部署时拿到的是**某一个窗口的区间**，不是平均值。
本脚本报每个单元上 q_t 的变异系数与 p99/p50 半宽比，作为"平均覆盖率"
之外的另一项代价。

输出：results/width_stability.csv
用法：python probe_width_stability.py [--combos etth1_dlinear ...] [--gain 0.2]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ALPHAS, cal_scores_from_cache
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS, ETTM2_SPLITS,
                               cell_quantiles, load_cache, load_ett)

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


def qt_path(y_true, y_pred, cal, alpha, gain, clip=20.0):
    """重放 QT 的 q_t 轨迹，返回 (n, C, H) 半宽序列。"""
    q0 = cell_quantiles(cal, alpha)
    q = q0.copy()
    eta = gain * q0
    lo_min, hi_max = q0 / clip, q0 * clip
    n = y_true.shape[0]
    out = np.empty_like(y_true)
    for t in range(n):
        out[t] = q
        err = ((y_true[t] < y_pred[t] - q) | (y_true[t] > y_pred[t] + q)).astype(float)
        q = np.clip(q + eta * (err - alpha), lo_min, hi_max)
    return out, q0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="*",
                    default=["etth1_dlinear", "ettm1_dlinear", "ettm2_dlinear",
                             "electricity_dlinear"])
    ap.add_argument("--gain", type=float, default=0.2)
    args = ap.parse_args()
    alpha = ALPHAS["95"]
    rows = []
    for combo in args.combos:
        ds, bb = combo.split("_", 1)
        cache = load_cache(os.path.join(BASE, "cache", f"{combo}.npz"))
        y, yp = cache["y_true"], cache["y_pred"]
        cal = cal_scores_from_cache(cache, load_series(ds), SPLITS[ds])
        qpath, q0 = qt_path(y, yp, cal, alpha, args.gain)
        cv = qpath.std(axis=0) / qpath.mean(axis=0)
        p99 = np.percentile(qpath, 99, axis=0) / np.median(qpath, axis=0)
        p1 = np.percentile(qpath, 1, axis=0) / np.median(qpath, axis=0)
        rows.append(dict(combo=combo, gain=args.gain,
                         width_cv_median=round(float(np.median(cv)), 4),
                         width_cv_p90=round(float(np.percentile(cv, 90)), 4),
                         width_p99_over_p50=round(float(np.median(p99)), 3),
                         width_p1_over_p50=round(float(np.median(p1)), 3),
                         step_over_width=round(float(args.gain), 3)))
        print(f"[{combo}] g={args.gain} width CV median={np.median(cv):.3f} "
              f"p90={np.percentile(cv, 90):.3f} | p99/p50={np.median(p99):.2f} "
              f"p1/p50={np.median(p1):.2f}", flush=True)
    out = os.path.join(BASE, "results", "width_stability.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(out):  # 保留其它 gain 的行
        old = pd.read_csv(out, encoding="utf-8-sig")
        old = old[~old.set_index(["combo", "gain"]).index.isin(
            new.set_index(["combo", "gain"]).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["combo", "gain"]).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
