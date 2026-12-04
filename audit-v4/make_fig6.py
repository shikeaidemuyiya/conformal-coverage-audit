"""fig6: tracking--stability frontier for the 12 ETT combinations (paper Figure 5).

Reads results/decay_front.csv and plots, for each ETT combination, the path
static -> qtd(beta=0.5) -> qtd(beta=0.3) -> qt(g=0.05) -> qt(g=0.20) in
(within-cell width CV, L4big worst-group gap) space; the bold red line is the
median across the 12 combinations.

Writes results/fig6_frontier.png and paper/figures/fig6_frontier.png.
"""
from __future__ import annotations

import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
FIG = os.path.abspath(os.path.join(BASE, "..", "paper", "latex", "figures"))

METHODS = ["static", "qtd.5", "qtd.3", "qt.05", "qt.20"]
ETT = ("etth1", "etth2", "ettm1", "ettm2")


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["font.size"] = 10

    df = pd.read_csv(os.path.join(RES, "decay_front.csv"), encoding="utf-8-sig")
    df = df[df["combo"].str.startswith(ETT)]

    fig, ax = plt.subplots(figsize=(7.3, 4.5), dpi=600)
    for _, g in df.groupby("combo"):
        g = g.set_index("method").loc[METHODS]
        ax.plot(g["width_cv"], g["L4big"], color="#9a9a9a", lw=1.2, marker="o",
                ms=3.6, zorder=2)

    med = df.groupby("method")[["width_cv", "L4big"]].median().loc[METHODS]
    ax.plot(med["width_cv"], med["L4big"], color="#c0392b", lw=3.0, marker="o",
            ms=7, zorder=4, label="median frontier")

    x, y = med["width_cv"].to_dict(), med["L4big"].to_dict()
    ax.annotate("static", (x["static"], y["static"]), xytext=(4, 8),
                textcoords="offset points", color="#c0392b", fontweight="bold",
                fontsize=9)
    ax.annotate("qtd $\\beta$=0.5", (x["qtd.5"], y["qtd.5"]), xytext=(7, 3),
                textcoords="offset points", color="#c0392b", fontweight="bold",
                fontsize=9)
    ax.annotate("qtd $\\beta$=0.3", (x["qtd.3"], y["qtd.3"]), xytext=(-60, 10),
                textcoords="offset points", color="#c0392b", fontweight="bold",
                fontsize=9)
    ax.annotate("qt g=0.05", (x["qt.05"], y["qt.05"]), xytext=(-18, 14),
                textcoords="offset points", color="#c0392b", fontweight="bold",
                fontsize=9)
    ax.annotate("qt g=0.20", (x["qt.20"], y["qt.20"]), xytext=(-26, -22),
                textcoords="offset points", color="#c0392b", fontweight="bold",
                fontsize=9)
    ax.annotate("faster gain\n(track more)", (x["qt.20"], y["qt.20"]),
                xytext=(8, -3), textcoords="offset points", color="#c0392b",
                fontsize=7.5)
    ax.annotate("decay gain\n(stabilise)", (x["qtd.5"], y["qtd.5"]),
                xytext=(-66, -14), textcoords="offset points", color="#2471a3",
                fontsize=7.5)

    ax.set_xlim(-0.02, 0.62)
    ax.set_ylim(0, 0.40)
    ax.set_xlabel("within-cell half-width coefficient of variation (median over cells)")
    ax.set_ylabel("worst-group gap  L4big  (|cov $-$ 0.95|)")
    ax.set_title("The tracking–stability frontier (12 ETT combinations, 95% nominal)",
                 fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    fig.tight_layout()

    out = os.path.join(RES, "fig6_frontier.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved:", out)
    if os.path.isdir(FIG):
        shutil.copyfile(out, os.path.join(FIG, "fig6_frontier.png"))
        print("copied to:", FIG)


if __name__ == "__main__":
    main()
