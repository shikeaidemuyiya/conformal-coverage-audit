"""选型表 + Pareto 前沿（评审 §5：从现有 CSV 长出交付物，不需新实验）。

输入：results/{ds}_{bb}_ladder.csv（12 组合 × static/aci×3γ × 3 水平）。
对每个 (dataset, backbone, level)：
  - 目标 1（边际优先）：|marg − nominal| ≤ 0.02 且 width 最小的方法；
  - 目标 2（条件稳健）：L4big（n≥200 大组）最小——第 7 轮评审纪律：条件结论一律以 L4big 报告；
  - Pareto 前沿：(winkler, L4big) 平面上不被支配的方法（两个目标都更小更好）。
输出 results/selection_table.csv。
"""
from __future__ import annotations

import csv
import glob
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")

DATASETS = ["etth1", "etth2", "ettm1", "ettm2"]
BACKBONES = ["dlinear", "patchtst", "itransformer"]
ALPHA_NOMINAL = {"80": 0.80, "90": 0.90, "95": 0.95}


def main():
    rows = []
    for ds in DATASETS + ["electricity"]:
        for bb in BACKBONES:
            path = os.path.join(OUT, f"{ds}_{bb}_ladder.csv")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                all_r = list(csv.DictReader(f))
            for lname, nominal in ALPHA_NOMINAL.items():
                cand = []
                for r in all_r:
                    if r["level"] != lname:
                        continue
                    label = r["method"] + (f"_g{r['gamma']}" if r["method"] == "aci" else "")
                    cand.append(dict(dataset=ds.upper(), backbone=bb, level=lname,
                                     method=label, grain=r.get("grain", ""),
                                     marg=float(r["marg"]),
                                     marg_gap=round(abs(float(r["marg"]) - nominal), 4),
                                     width=float(r["width"]),
                                     winkler=float(r["winkler"]),
                                     L3=float(r["L3"]), L4=float(r["L4"]),
                                     L4big=float(r.get("L4big") or "nan")))
                # 目标 1：边际优先（|gap|≤0.02 中 width 最小）
                ok = [c for c in cand if c["marg_gap"] <= 0.02]
                pick1 = min(ok, key=lambda c: c["width"]) if ok else None
                # 目标 2：条件稳健（L4big 最小——第 7 轮评审：条件结论一律以 L4big 报告）
                pick2 = min(cand, key=lambda c: c["L4big"])
                # Pareto (winkler, L4big)
                pareto = []
                for c in cand:
                    dominated = any(o is not c and o["winkler"] <= c["winkler"]
                                    and o["L4big"] <= c["L4big"]
                                    and (o["winkler"] < c["winkler"] or o["L4big"] < c["L4big"])
                                    for o in cand)
                    if not dominated:
                        c["pareto"] = 1
                        pareto.append(c)
                    else:
                        c["pareto"] = 0
                for c in cand:
                    c["pick_marginal"] = int(c is pick1)
                    c["pick_conditional"] = int(c is pick2)
                rows.extend(cand)

    keys = ["dataset", "backbone", "level", "method", "grain", "marg", "marg_gap",
            "width", "winkler", "L3", "L4", "L4big", "pareto", "pick_marginal", "pick_conditional"]
    path = os.path.join(OUT, "selection_table.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
    print("saved:", path, len(rows), "rows")

    # 摘要打印：95% 水平的推荐与 Pareto
    print("\n=== 95% 推荐 ===")
    for ds in DATASETS + ["electricity"]:
        for bb in BACKBONES:
            sel = [r for r in rows if r["dataset"] == ds.upper() and r["backbone"] == bb
                   and r["level"] == "95"]
            if not sel:
                continue
            p1 = next((r for r in sel if r["pick_marginal"]), None)
            p2 = next((r for r in sel if r["pick_conditional"]), None)
            pt = ",".join(r["method"] for r in sel if r["pareto"])
            print(f"{ds.upper():<6} {bb:<12} 边际优先→{p1['method'] if p1 else '无(|gap|>0.02)'}"
                  f"  条件稳健→{p2['method']:<12} Pareto=[{pt}]")


if __name__ == "__main__":
    main()
