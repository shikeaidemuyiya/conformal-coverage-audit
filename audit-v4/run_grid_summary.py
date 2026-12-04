"""重建 grid_summary_95.csv。

源：results/{ds}_{bb}_ladder.csv（含 L4big / L4shape / QT / PI）。
输出每 (ds, bb) 95% 的全部方法行：static、aci(γ)、qt(g)、pi(g)，
列：marg/L0–L4/L4big/L4shape/joint/winkler/width/grain + 诊断列。

第 13 轮评审 §2 之后 method 有四个值（原来只有 static/aci）——这正是"被审计的在线
方法只有 ACI 一个"的修复。
"""
from __future__ import annotations

import glob
import os

import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LEVEL = 95
METHODS = ("static", "aci", "qt", "pi")
rows = []
for path in sorted(glob.glob(os.path.join(BASE, "*_ladder.csv"))):
    tag = os.path.basename(path).replace("_ladder.csv", "")
    if tag.startswith(("fig", "c1", "grid", "electricity_ladder")) or "hetnorm" in tag:
        continue
    ds, bb = tag.split("_", 1)
    df = pd.read_csv(path)
    for _, r in df[(df["level"] == LEVEL) & (df["method"].isin(METHODS))].iterrows():
        rows.append({
            "dataset": ds.upper(), "backbone": bb, "method": r["method"],
            "gamma": r["gamma"] if r["method"] != "static" else "",
            "grain": r.get("grain", ""),
            "marg": r["marg"], "L0": r["L0"], "L1": r["L1"], "L2": r["L2"],
            "L3": r["L3"], "L4": r["L4"], "L4big": r.get("L4big", ""),
            "L4shape": r.get("L4shape", ""),
            "joint": r["joint"], "winkler": r["winkler"], "width": r["width"],
            "floor_hit": r.get("floor_hit", ""), "windup": r.get("windup", ""),
        })

out = os.path.join(BASE, "grid_summary_95.csv")
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print("saved:", out, len(rows), "rows")
