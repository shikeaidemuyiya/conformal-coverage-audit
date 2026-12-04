"""时间局部层：把"整段单元覆盖率"换成"384 窗连续块的覆盖率"再看一遍（第 13 轮评审 §2 追问）。

在线校正把整段（whole-stream）单元覆盖率钉到名义值，这是它的长期平均保证。
但部署关心的是"任何一段"的覆盖率。本脚本把每个 (c,h) 单元的测试序列按 384 窗
（= 审计主判据的块长）切成连续块，报 max |cov_block − (1−α)|，与整段 L3 并列。

若整段 L3 → 0.002 而块级 max 仍在 0.1 量级，则失效不是被消除，而是从"单元层"
挪到了"时间局部层"——这正是块 bootstrap 判据原本就在度量的东西。

输出：results/block_coverage.csv
用法：python probe_block_coverage.py [--combos ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ACI_BUFFER, ALPHAS, cal_scores_from_cache
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS, ETTM2_SPLITS,
                               aci_cellwise, load_cache, load_ett, pi_cellwise,
                               qt_cellwise, static_conformal_cellwise)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}
BLOCK = 384


def load_series(ds):
    if ds == "traffic":
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="*",
                    default=["etth1_dlinear", "ettm1_dlinear", "ettm2_dlinear",
                             "electricity_dlinear", "traffic_dlinear"])
    args = ap.parse_args()
    alpha = ALPHAS["95"]
    rows = []
    for combo in args.combos:
        ds, bb = combo.split("_", 1)
        series = load_series(ds)
        cache = load_cache(os.path.join(BASE, "cache", f"{combo}.npz"))
        y, yp = cache["y_true"], cache["y_pred"]
        cal = cal_scores_from_cache(cache, series, SPLITS[ds])
        runs = [("static", static_conformal_cellwise(y, yp, cal, alpha)),
                ("aci.01", aci_cellwise(y, yp, cal, alpha, 0.01, ACI_BUFFER)[:2]),
                ("qt.05", qt_cellwise(y, yp, cal, alpha, 0.05)[:2]),
                ("qt.20", qt_cellwise(y, yp, cal, alpha, 0.20)[:2]),
                ("pi.05", pi_cellwise(y, yp, cal, alpha, 0.05)[:2])]
        n = y.shape[0]
        nb = n // BLOCK
        for name, (lo, hi) in runs:
            cov = (y >= lo) & (y <= hi)
            whole = cov.mean(axis=0)                      # (C,H)
            l3 = float(np.abs(whole - (1 - alpha)).max())
            # 块级：只取完整的 nb 个块
            cb = cov[:nb * BLOCK].reshape(nb, BLOCK, *cov.shape[1:]).mean(axis=1)  # (nb,C,H)
            dev = np.abs(cb - (1 - alpha))                # (nb,C,H)
            rows.append(dict(combo=combo, method=name, n_blocks=nb,
                             L3_whole=round(l3, 4),
                             block_max=round(float(dev.max()), 4),
                             block_p50=round(float(np.median(dev)), 4),
                             block_mean=round(float(dev.mean()), 4)))
            print(f"[{combo}] {name:<7} blocks={nb} whole-L3={l3:.4f} "
                  f"block max={dev.max():.4f} p50={np.median(dev):.4f} "
                  f"mean={dev.mean():.4f}", flush=True)
    out = os.path.join(BASE, "results", "block_coverage.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(out):
        old = pd.read_csv(out, encoding="utf-8-sig")
        old = old[~old["combo"].isin(new["combo"].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["combo", "method"]).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
