"""聚合 results/multiseed.csv 与 seed 0 基线 → 论文用 seed 稳健性汇总。

输出（stdout + results/multiseed_summary.csv）：
  每 torch 组合：L3/L4big verdict 三 seed 对照、FDR 三 seed、关键量跨 seed 范围、RMSE 相对极差。
用法：python aggregate_multiseed.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

TORCH_COMBOS = [f"{ds}_{bb}" for ds in ["etth1", "etth2", "ettm1", "ettm2"]
                for bb in ["patchtst", "itransformer"]] + \
               ["electricity_itransformer", "traffic_itransformer"]


def s0_row(ds, bb):
    nb = pd.read_csv(os.path.join(BASE, "results", "null_band_robust.csv"))
    r = nb[(nb.dataset == ds.upper()) & (nb.backbone == bb) & (nb.block == 384)
           & (nb["alpha"] == 0.05)]
    l3 = r[r.level == "L3"].iloc[0]
    l4 = r[r.level == "L4big"].iloc[0]
    grid = pd.read_csv(os.path.join(BASE, "results", "grid_summary_95.csv"))
    g = grid[(grid.dataset == ds.upper()) & (grid.backbone == bb)
             & (grid.method == "static")].iloc[0]
    # seed0 RMSE：从主 cache 精确重算（grid_summary 无 rmse 列）
    ck = np.load(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
    rmse0 = float(np.sqrt(((ck["y_true"] - ck["y_pred"]) ** 2).mean()))
    return dict(L3_obs=l3["obs"], L3_q95=l3["null_q95"],
                L3_fdr=l3["n_sig_fdr"] / l3["n_groups"],
                L4big_obs=l4["obs"], L4big_q95=l4["null_q95"],
                L4big_fdr=l4["n_sig_fdr"] / l4["n_groups"],
                L0_gap=g["marg"], rmse=rmse0)


def main():
    df = pd.read_csv(os.path.join(BASE, "results", "multiseed.csv"))
    rows = []
    for combo in TORCH_COMBOS:
        if not (df.combo == combo).any():
            continue
        ds, bb = combo.split("_", 1)
        b = s0_row(ds, bb)
        sub = df[df.combo == combo].sort_values("seed")
        r = {"combo": combo,
             "L3_verdict_s0": "out" if b["L3_obs"] > b["L3_q95"] else "in",
             "L3_verdict_s12": "/".join(sub.L3_verdict),
             "L4big_verdict_s0": "out" if b["L4big_obs"] > b["L4big_q95"] else "in",
             "L4big_verdict_s12": "/".join(sub.L4big_verdict),
             "L3_fdr_s0": round(b["L3_fdr"], 2), "L3_fdr_s12": "/".join(sub.L3_fdr.astype(str)),
             "L4big_fdr_s0": round(b["L4big_fdr"], 2), "L4big_fdr_s12": "/".join(sub.L4big_fdr.astype(str)),
             "L3_obs_s0": b["L3_obs"], "L3_obs_s12": "/".join(sub.L3_obs.astype(str)),
             "L4big_obs_s0": b["L4big_obs"], "L4big_obs_s12": "/".join(sub.L4big_obs.astype(str)),
             "L0_gap_s0": b["L0_gap"], "L0_gap_s12": "/".join(sub.L0_obs.astype(str)),
             "rmse_s0": b["rmse"], "rmse_s12": "/".join(sub.rmse.astype(str))}
        rm = np.array([b["rmse"]] + sub.rmse.tolist())
        r["rmse_spread"] = round(float(rm.max() / rm.min() - 1), 3)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "results", "multiseed_summary.csv"),
               index=False, encoding="utf-8-sig")
    flips = 0
    for i in range(len(out)):
        r = out.iloc[i]
        if any(x != r.L3_verdict_s0 for x in r.L3_verdict_s12.split("/")):
            flips += 1
        if any(x != r.L4big_verdict_s0 for x in r.L4big_verdict_s12.split("/")):
            flips += 1
    print(out.to_string())
    print(f"\nverdict flips across {len(out)} combos x 2 new seeds: {flips}")
    print("rmse relative spread (max/min-1):", out.rmse_spread.describe().round(3).to_dict())


if __name__ == "__main__":
    main()
