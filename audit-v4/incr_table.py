"""§5 时间耦合机制表：static → ACI(γ=0.01) 在 95% 的四层增量（含 L4big）。"""
from __future__ import annotations

import glob
import os

import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
for path in sorted(glob.glob(os.path.join(BASE, "*_ladder.csv"))):
    tag = os.path.basename(path).replace("_ladder.csv", "")
    print("reading", tag, flush=True)
    df = pd.read_csv(path)
    s = df[(df["method"] == "static") & (df["level"] == 95)].iloc[0]
    a = df[(df["method"] == "aci") & (df["gamma"] == 0.01) & (df["level"] == 95)].iloc[0]
    print(f"{tag}: marg {s['marg']:.3f}->{a['marg']:.3f} | "
          f"dL2={a['L2'] - s['L2']:+.3f} dL3={a['L3'] - s['L3']:+.3f} "
          f"dL4={a['L4'] - s['L4']:+.3f} ({s['L4']:.3f}->{a['L4']:.3f}) "
          f"dL4big={a['L4big'] - s['L4big']:+.3f} ({s['L4big']:.3f}->{a['L4big']:.3f})")
