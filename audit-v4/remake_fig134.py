"""Redraw fig1 / fig3 / fig4 at 600 dpi so that each figure matches its caption.

fig1  ladder morphology: L0..L4big worst-group gap, 16 dataset-backbone combos (static, 95%)
fig3  16-combination L4big bars + block-384 null-band q95 verdict overlay (static, 95%)
fig4  ETTh1/DLinear variance-drift probe: marginal / L4big / Winkler vs k (abrupt), static + ACI

Sources: results/*_ladder.csv, results/null_band_robust.csv, results/c1b_var_drift.csv
Writes to results/ and paper/figures/.
"""
from __future__ import annotations

import glob
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
FIG = os.path.abspath(os.path.join(BASE, "..", "paper", "latex", "figures"))

DPI = 600

COLORS = {"ETTH1": "#7f8c8d", "ETTH2": "#c0392b", "ETTM1": "#d35400",
          "ETTM2": "#8e44ad", "ELECTRICITY": "#2980b9", "TRAFFIC": "#16a085"}
DNAME = {"ETTH1": "ETTh1", "ETTH2": "ETTh2", "ETTM1": "ETTm1", "ETTM2": "ETTm2",
         "ELECTRICITY": "Electricity", "TRAFFIC": "Traffic"}
BBNAME = {"dlinear": "DLinear", "patchtst": "PatchTST", "itransformer": "iTransformer"}
BBSHORT = {"dlinear": "D", "patchtst": "P", "itransformer": "iT"}
LS = {"dlinear": "-", "patchtst": "--", "itransformer": ":"}
MARK = {"dlinear": "o", "patchtst": "s", "itransformer": "^"}
DS_ORDER = ["ETTH1", "ETTH2", "ETTM1", "ETTM2", "ELECTRICITY", "TRAFFIC"]
BB_ORDER = ["dlinear", "patchtst", "itransformer"]

LAYERS = ["L0", "L1", "L2", "L3", "L4", "L4big"]
LAYLAB = ["L0", "L1", "L2", "L3", "L4\n(n$\\geq$30)", "L4big\n(n$\\geq$200)"]


def load_ladders():
    rows = []
    for p in glob.glob(os.path.join(RES, "*_ladder.csv")):
        stem = os.path.basename(p)[: -len("_ladder.csv")]
        if stem.endswith("_hetnorm"):
            continue
        ds, bb = stem.split("_", 1)
        d = pd.read_csv(p, encoding="utf-8-sig")
        s = d[(d.method == "static") & (d.level == 95)]
        if s.empty:
            continue
        r = s.iloc[0]
        rows.append(dict(dataset=ds.upper(), backbone=bb,
                         **{k: float(r[k]) for k in LAYERS}))
    order = {(d, b): i for i, (d, b) in enumerate(
        [(d, b) for d in DS_ORDER for b in BB_ORDER])}
    rows.sort(key=lambda r: order.get((r["dataset"], r["backbone"]), 99))
    return rows


def fig1(rows):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=DPI)
    x = np.arange(len(LAYERS))
    for r in rows:
        ax.plot(x, [r[k] for k in LAYERS], color=COLORS[r["dataset"]],
                ls=LS[r["backbone"]], marker=MARK[r["backbone"]], ms=4.0,
                lw=1.3, alpha=0.9, zorder=2)
    med = [float(np.median([r[k] for r in rows])) for k in LAYERS]
    ax.plot(x, med, color="black", lw=2.6, marker="o", ms=5.5, zorder=4,
            label="median")
    ax.set_xticks(x)
    ax.set_xticklabels(LAYLAB)
    ax.set_xlabel("audit layer (group size)")
    ax.set_ylabel("worst-group coverage gap  |coverage $-$ 0.95|")
    ax.set_title("Ladder morphology, 16 dataset$-$backbone combinations (static, 95%)")
    ax.set_ylim(0, 0.96)
    ax.grid(True, axis="y", alpha=0.3)
    h1 = [Line2D([], [], color=COLORS[d], lw=1.8, label=DNAME[d]) for d in DS_ORDER]
    h2 = [Line2D([], [], color="0.35", ls=LS[b], marker=MARK[b], ms=4,
                 label=BBNAME[b]) for b in BB_ORDER]
    h2.append(Line2D([], [], color="black", lw=2.6, label="median"))
    leg1 = ax.legend(handles=h1, loc="upper left", fontsize=7, ncol=2,
                     title="dataset", title_fontsize=7.5, frameon=True)
    ax.add_artist(leg1)
    ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.0, 0.77),
              fontsize=7, ncol=1, title="backbone", title_fontsize=7.5,
              frameon=True)
    fig.tight_layout()
    out = os.path.join(RES, "fig1_ladder.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig3(rows):
    nb = pd.read_csv(os.path.join(RES, "null_band_robust.csv"), encoding="utf-8-sig")
    nb = nb[(nb.block == 384) & (nb.level == "L4big") & np.isclose(nb.alpha, 0.05)]
    q = {(r.dataset, r.backbone): float(r.null_q95) for r in nb.itertuples()}

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=DPI)
    labels = [f"{DNAME[r['dataset']]}$-${BBSHORT[r['backbone']]}" for r in rows]
    obs = [r["L4big"] for r in rows]
    q95 = [q[(r["dataset"], r["backbone"])] for r in rows]
    cols = ["#c0392b" if o > z else "#2980b9" for o, z in zip(obs, q95)]
    xi = np.arange(len(rows))
    ax.bar(xi, obs, width=0.68, color=cols, edgecolor="white", lw=0.6, zorder=2)
    for i, z in enumerate(q95):
        ax.hlines(z, i - 0.36, i + 0.36, color="black", lw=1.5, zorder=3)
    # separators between datasets
    group = [r["dataset"] for r in rows]
    for i in range(1, len(rows)):
        if group[i] != group[i - 1]:
            ax.axvline(i - 0.5, color="0.8", lw=0.8, zorder=1)
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("L4big worst-group gap  |coverage $-$ 0.95|")
    ax.set_title("16-combination grid at L4big with block-384 null-band verdicts (static, 95%)")
    ax.set_ylim(0, 0.9)
    ax.grid(True, axis="y", alpha=0.3)
    h = [Line2D([], [], color="#c0392b", lw=8, label="outside null band"),
         Line2D([], [], color="#2980b9", lw=8, label="inside null band"),
         Line2D([], [], color="black", lw=1.5, label="null-band q95")]
    ax.legend(handles=h, loc="upper left", fontsize=7.5, frameon=True)
    fig.tight_layout()
    out = os.path.join(RES, "fig3_grid_L4big.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig4():
    c = pd.read_csv(os.path.join(RES, "c1b_var_drift.csv"), encoding="utf-8-sig")
    c = c[(c.kind == "abrupt") & (c.level == 95)]
    series = [("static", "", "Static", "#111111", "o", "-")]
    series += [(f"{g}", f"{g}", f"ACI $\\gamma$={g}", col, mk, ls) for
               g, col, mk, ls in [("0.01", "#2980b9", "s", "-"),
                                  ("0.05", "#d35400", "^", "--"),
                                  ("0.20", "#8e44ad", "D", ":")]]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), dpi=DPI)
    ks = [1.0, 1.5, 2.0, 3.0]
    ks_lab = ["1.0\n(base)", "1.5", "2.0", "3.0"]
    for ax, (col, ylab, ylim) in zip(
            axes,
            [("marg", "marginal coverage", (0.72, 1.00)),
             ("L4big", "L4big worst-group gap", (0.0, 0.72)),
             ("winkler", "Winkler score (native units)", (0.0, 78.0))]):
        for key, g, lab, colr, mk, ls in series:
            if key == "static":
                s = c[c.method == "static"].set_index("k")
            else:
                s = c[(c.method == "aci") & np.isclose(c.gamma, float(g))].set_index("k")
            ys = [float(s.loc[k, col]) for k in ks]
            ax.plot(ks, ys, marker=mk, ms=4.0, lw=1.4, color=colr, ls=ls, label=lab)
        if col == "marg":
            ax.axhline(0.95, color="grey", lw=1.0, ls="--")
            ax.text(2.95, 0.958, "nominal 0.95", fontsize=6, color="0.45",
                    ha="right", va="bottom")
        ax.set_xlabel("variance factor $k$")
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_xticks(ks)
        ax.set_xticklabels(ks_lab, fontsize=7)
        ax.set_xlim(0.9, 3.1)
        ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=6.5, loc="lower left", frameon=True)
    fig.suptitle("Variance-drift probe, ETTh1/DLinear, abrupt, 95%", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(RES, "fig4_var_drift.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    rows = load_ladders()
    print(f"ladder rows: {len(rows)}")
    for fn in (lambda: fig1(rows), lambda: fig3(rows), fig4):
        p = fn()
        print("saved:", p)
        if os.path.isdir(FIG):
            shutil.copyfile(p, os.path.join(FIG, os.path.basename(p)))


if __name__ == "__main__":
    main()
