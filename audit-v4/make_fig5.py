"""fig5: failure-type map in null-band-normalized coordinates (English labels).

Reads results/null_band.csv (M=500, original 9 combos) and
results/null_band_robust.csv (M=200, remaining combos) at block 48, alpha=0.05,
levels L2 / L4big; plots x = L2 obs/q95 vs y = L4big obs/q95.
Writes results/fig5_failure_map.png and paper/figures/fig5_failure_map.png.
"""
from __future__ import annotations

import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")
FIG = os.path.abspath(os.path.join(BASE, "..", "paper", "latex", "figures"))


def main():
    nb1 = pd.read_csv(os.path.join(OUT, "null_band.csv"), encoding="utf-8-sig")
    nb2 = pd.read_csv(os.path.join(OUT, "null_band_robust.csv"), encoding="utf-8-sig")
    nb2 = nb2[nb2["block"] == 48]
    nb = pd.concat([nb1, nb2], ignore_index=True)
    nb = nb[(np.isclose(nb["alpha"], 0.05)) & (nb["level"].isin(["L2", "L4big"]))]
    nb = nb.drop_duplicates(subset=["dataset", "backbone", "level"], keep="first")
    piv = nb.pivot_table(index=["dataset", "backbone"], columns="level",
                         values=["obs", "null_q95"])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=600)
    colors = {"ETTH1": "#7f8c8d", "ETTH2": "#c0392b", "ETTM1": "#d35400",
              "ETTM2": "#8e44ad", "ELECTRICITY": "#2980b9", "TRAFFIC": "#16a085"}
    name = {"ETTH1": "ETTh1", "ETTH2": "ETTh2", "ETTM1": "ETTm1", "ETTM2": "ETTm2",
            "ELECTRICITY": "Electricity", "TRAFFIC": "Traffic"}
    bbname = {"dlinear": "D", "patchtst": "P", "itransformer": "iT"}
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    marker = {"dlinear": "o", "patchtst": "s", "itransformer": "^"}
    pts = []
    for (d, bb), row in piv.iterrows():
        x = float(row[("obs", "L2")] / row[("null_q95", "L2")])
        y = float(row[("obs", "L4big")] / row[("null_q95", "L4big")])
        pts.append((x, y, d, bb))
        ax.scatter(x, y, s=62, color=colors.get(d, "k"), marker=marker.get(bb, "o"),
                   edgecolor="white", linewidth=0.7, zorder=3)
    order = ["ETTH1", "ETTH2", "ETTM1", "ETTM2", "ELECTRICITY", "TRAFFIC"]
    h1 = [Line2D([], [], marker="o", ls="", color=colors[c], label=name[c]) for c in order]
    h2 = [Line2D([], [], marker=marker[b], ls="", color="0.35",
                 label={"dlinear": "DLinear", "patchtst": "PatchTST",
                        "itransformer": "iTransformer"}[b]) for b in ("dlinear", "patchtst", "itransformer")]
    leg1 = ax.legend(handles=h1, loc="lower right", fontsize=7, title="dataset",
                     frameon=True, title_fontsize=7.5)
    ax.add_artist(leg1)
    ax.legend(handles=h2, loc="center right", fontsize=7, title="backbone",
              frameon=True, title_fontsize=7.5)
    ax.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax.axvline(1.0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("cross-sectional axis: L2 obs / null-band q95 (block 48, static 95%)")
    ax.set_ylabel("temporal axis: L4big obs / null-band q95 (block 48)")
    ax.set_title("Failure-type map, null-band-normalized coordinates (>1 = out of band)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    # zoom on the ETT cluster: nine of sixteen points sit in x<=7, y<=2.5
    ax.add_patch(Rectangle((0.15, 0.12), 6.85, 2.35, fill=False,
                           edgecolor="0.45", lw=0.8, linestyle=":"))
    axin = ax.inset_axes([0.04, 0.58, 0.34, 0.34])
    for x, y, d, bb in pts:
        axin.scatter(x, y, s=24, color=colors.get(d, "k"), marker=marker.get(bb, "o"),
                     edgecolor="white", linewidth=0.5, zorder=3)
    axin.axhline(1.0, color="grey", lw=0.7, linestyle="--")
    axin.axvline(1.0, color="grey", lw=0.7, linestyle="--")
    axin.set_xlim(0, 7)
    axin.set_ylim(0, 2.5)
    axin.tick_params(labelsize=5, length=2)
    axin.grid(True, alpha=0.25)
    axin.set_title("ETT cluster (zoom)", fontsize=6.5, pad=2)
    fig.tight_layout()
    p = os.path.join(OUT, "fig5_failure_map.png")
    fig.savefig(p)
    plt.close(fig)
    if os.path.isdir(FIG):
        shutil.copyfile(p, os.path.join(FIG, "fig5_failure_map.png"))
    print("saved:", p)


if __name__ == "__main__":
    main()
