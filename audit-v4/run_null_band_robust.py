"""块长鲁棒性重算（第 8 轮评审第 0 步收尾）。

IACT 表（autocorr_block.csv）显示 etth2/ettm1/ettm2/electricity 的 cal 或 test 段
p95 IACT 超过 96（ettm1 cal 中位 117–132、ettm2 test 中位 101–118）——块 48 的
零带对这些数据集偏窄。按块 96 与 384 两档重算（384 覆盖全部 p95；electricity
个别单元 max 856 仍超，随行披露），检验超带结论是否存活。
输出 null_band_robust.csv（含 block 列）；ETTh1 不重算（cal 44–46 ≈ 48、test 更低，
块 48 保守方向）。
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.null_band import null_and_significance
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, load_cache)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}
COMBOS = [("etth2", "dlinear"), ("etth2", "patchtst"),
          ("ettm1", "dlinear"), ("ettm1", "patchtst"),
          ("ettm2", "dlinear"), ("ettm2", "patchtst"),
          ("electricity", "dlinear")]
BLOCKS = (96, 384)


def load_series(ds):
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    from cp_audit.protocol import load_ett
    return load_ett(path)


def main():
    keys = ["dataset", "backbone", "block", "alpha", "level", "obs", "null_mean",
            "null_q95", "null_max", "n_groups", "min_group_n", "max_group_n",
            "n_sig_fdr"]
    out = []
    for ds, bb in COMBOS:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        series = load_series(ds)
        M = 200 if ds == "electricity" else 500
        for block in BLOCKS:
            rows = null_and_significance(cache, series, SPLITS[ds],
                                         [0.20, 0.10, 0.05], M=M, block=block)
            for r in rows:
                r.update(dataset=ds.upper(), backbone=bb, block=block)
            out += [{k: r.get(k, "") for k in keys} for r in rows]
            line = " ".join(f"{r['level']}:{r['obs']:.3f}/{r['null_q95']:.3f}"
                            f"({'超' if r['obs'] > r['null_q95'] else '带内'})"
                            for r in rows if r["alpha"] == 0.05)
            print(f"[{ds}_{bb}] block={block} 95% {line}", flush=True)

    path = os.path.join(BASE, "results", "null_band_robust.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    print("saved:", path)


if __name__ == "__main__":
    main()
