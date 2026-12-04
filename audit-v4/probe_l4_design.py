"""L4 层的组空间诊断：供表 1/表 2 表注引用（第 13 轮评审 §3）。

回答两个表注问题：
1. 判定用的 L4big 组覆盖了全部单元的百分之多少？（组空间占比 + 单元质量占比）
   组空间 = C×H×4 个 (c,h,桶) 组合；单元 = (窗口, 通道) 对。
2. 桶边界是"全通道池化"的，桶号会不会退化成通道尺度的代理？
   —— 报每单元出现的不同桶数、以及"通道平均 std ↔ 平均桶号"的 Spearman。

输出：results/l4_group_coverage.csv
用法：python probe_l4_design.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, exante_buckets, load_cache, load_ett)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}
NBUCKET = 4  # qs = (0.5, 0.8, 0.95) ⟹ 桶号 0..3
MIN_N = 200


def load_series(ds):
    if ds == "traffic":
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def main():
    rows = []
    combos = sorted((ds, bb) for ds in SPLITS for bb in
                    ("dlinear", "itransformer")
                    if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    for ds, bb in combos:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        N, C, H = cache["y_true"].shape
        bk = exante_buckets(load_series(ds), cache["win_start"], splits=SPLITS[ds])
        # 每单元 (c,h)：桶分布（与 h 无关，逐通道统计一次）
        per_cell_buckets = []
        units_adm = 0
        groups_adm = 0
        for c in range(C):
            vals, cnts = np.unique(bk[:, c], return_counts=True)
            keep = [(v, n) for v, n in zip(vals, cnts) if n >= MIN_N and v >= 0]
            groups_adm += len(keep)
            units_adm += sum(n for _, n in keep)
            per_cell_buckets.append(len(keep))
        total_groups = C * H * NBUCKET
        # 渠道尺度 vs 平均桶号（桶退化为尺度代理的程度）
        std_c = np.zeros(C)
        tr_lo, tr_hi = SPLITS[ds]["train"]
        s = load_series(ds)[tr_lo:tr_hi]
        sw = np.lib.stride_tricks.sliding_window_view(s, 48, axis=0)
        std_c = np.std(sw, axis=2).mean(axis=0)
        mean_b = bk.mean(axis=0)
        rho = spearmanr(std_c, mean_b).correlation if C > 2 else float("nan")
        rows.append(dict(dataset=ds.upper(), backbone=bb, N=N, C=C, H=H,
                         groups_possible=total_groups,
                         groups_admissible=groups_adm * H,
                         group_share=round(groups_adm * H / total_groups, 4),
                         unit_share=round(units_adm * H / (N * C * H), 4),
                         buckets_per_cell_median=float(np.median(per_cell_buckets)),
                         cells_with_3plus_buckets=round(
                             float(np.mean(np.array(per_cell_buckets) >= 3)), 3),
                         spearman_std_vs_bucket=round(float(rho), 3)))
        print(f"[{ds}_{bb}] groups {groups_adm * H}/{total_groups} "
              f"({groups_adm * H / total_groups:.1%}), units "
              f"{units_adm * H / (N * C * H):.2%}, buckets/cell "
              f"median {np.median(per_cell_buckets):.0f}, rho(std,bucket) {rho:+.2f}",
              flush=True)
    out = os.path.join(BASE, "results", "l4_group_coverage.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
