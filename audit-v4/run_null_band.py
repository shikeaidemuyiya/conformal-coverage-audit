"""零分布带 + 显著性跑批：8 组合 × 3 名义水平 → results/null_band.csv。

每行：组合 × alpha × level（L0–L4、L4big）的观测 Δ、零带（mean/q95/max）、
组数、组大小范围、BH-FDR(0.05) 显著组数。
L4 = 全组（n≥30）；L4big = 大组（n≥200，防小组机械放大）。
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.null_band import null_and_significance
from cp_audit.protocol import DATASETS, load_cache, load_ett
from cp_audit.analysis import ALPHAS

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
OUT = os.path.join(BASE, "results")
COMBOS = [(ds, bb) for ds in DATASETS for bb in ["dlinear", "patchtst"]]


def main():
    all_rows = []
    for ds, bb in COMBOS:
        tag = f"{ds.lower()}_{bb}"
        cache = load_cache(os.path.join(CACHE, f"{tag}.npz"))
        series = load_ett(os.path.join(BASE, "data", f"{ds}.csv"))
        rows = null_and_significance(cache, series, DATASETS[ds],
                                     list(ALPHAS.values()), M=500)
        for r in rows:
            r.update(dataset=ds.upper(), backbone=bb)
        all_rows.extend(rows)
        print(f"[{tag}] done")

    keys = ["dataset", "backbone", "alpha", "level", "obs", "null_mean", "null_q95",
            "null_max", "n_groups", "min_group_n", "max_group_n", "n_sig_fdr"]
    path = os.path.join(OUT, "null_band.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in keys} for r in all_rows])
    print("saved:", path)

    # 摘要：95% 水平
    print("\n=== 95%: obs vs null_q95 (n_sig_fdr) ===")
    for r in all_rows:
        if r["alpha"] == 0.05:
            flag = "超带" if r["obs"] > r["null_q95"] else "带内"
            print(f"{r['dataset']:<6} {r['backbone']:<8} {r['level']:<5} "
                  f"obs={r['obs']:.3f} q95={r['null_q95']:.3f} {flag} "
                  f"sig={r['n_sig_fdr']}/{r['n_groups']}")


if __name__ == "__main__":
    main()
