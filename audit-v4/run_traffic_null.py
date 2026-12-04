"""Traffic 零带（块 48/96/384）→ 追加到 null_band_robust.csv。"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.null_band import null_and_significance
from cp_audit.protocol import load_cache

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"train": (0, 12185), "cal": (12185, 15692), "test": (15692, 17544)}
KEYS = ["dataset", "backbone", "block", "alpha", "level", "obs", "null_mean",
        "null_q95", "null_max", "n_groups", "min_group_n", "max_group_n",
        "n_sig_fdr"]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "traffic_dlinear"
    bb = tag.split("_", 1)[1]
    series = np.load(os.path.join(BASE, "data", "traffic.npy"))
    cache = load_cache(os.path.join(BASE, "cache", f"{tag}.npz"))
    out = []
    for block, M in [(48, 200), (96, 200), (384, 200)]:
        rows = null_and_significance(cache, series, SPLITS,
                                     [0.20, 0.10, 0.05], M=M, block=block)
        for r in rows:
            r.update(dataset="TRAFFIC", backbone=bb, block=block)
        out += [{k: r.get(k, "") for k in KEYS} for r in rows]
        line = " ".join(
            f"{r['level']}:{r['obs']:.3f}/{r['null_q95']:.3f}"
            + ("(超)" if r["obs"] > r["null_q95"] else "(带内)")
            for r in rows if r["alpha"] == 0.05)
        print(f"[{tag}] block={block} 95% {line}", flush=True)

    path = os.path.join(BASE, "results", "null_band_robust.csv")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEYS)
        w.writerows(out)
    print("appended:", path)


if __name__ == "__main__":
    main()
