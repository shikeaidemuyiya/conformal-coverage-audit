"""生成论文 Table 3 / Table A1（Markdown），数字直接取自 CSV，避免手工转录。

Table 3 : 16 组合 × {static, ACI, QT, PI} 的 L0 / L3 / L4big（95%）
Table A1: 代表组合的单元级收敛与水平/形状分解（cell_convergence.csv）
"""
from __future__ import annotations

import os

import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ORDER = [("ETTH1", "dlinear"), ("ETTH1", "patchtst"), ("ETTH1", "itransformer"),
         ("ETTH2", "dlinear"), ("ETTH2", "patchtst"), ("ETTH2", "itransformer"),
         ("ETTM1", "dlinear"), ("ETTM1", "patchtst"), ("ETTM1", "itransformer"),
         ("ETTM2", "dlinear"), ("ETTM2", "patchtst"), ("ETTM2", "itransformer"),
         ("ELECTRICITY", "dlinear"), ("ELECTRICITY", "itransformer"),
         ("TRAFFIC", "dlinear"), ("TRAFFIC", "itransformer")]
NAME = {"ETTH1": "ETTh1", "ETTH2": "ETTh2", "ETTM1": "ETTm1", "ETTM2": "ETTm2",
        "ELECTRICITY": "Electricity", "TRAFFIC": "Traffic"}
BB = {"dlinear": "DLinear", "patchtst": "PatchTST", "itransformer": "iTransformer"}


def cell(df, ds, bb, meth, gamma=None):
    q = df[(df.dataset == ds) & (df.backbone == bb) & (df.method == meth)]
    if gamma is not None:
        q = q[q.gamma == gamma]
    if q.empty:
        return "—"
    r = q.iloc[0]
    return f"{r.marg:.3f} / {r.L3:.3f} / {r.L4big:.3f}"


def main():
    df = pd.read_csv(os.path.join(BASE, "grid_summary_95.csv"), encoding="utf-8-sig")
    print("| Combination | static | ACI $\\gamma{=}0.01$ | QT $g{=}0.05$ | PI $g{=}0.05$ |")
    print("|---|---|---|---|---|")
    for ds, bb in ORDER:
        row = [f"{NAME[ds]} / {BB[bb]}"]
        row.append(cell(df, ds, bb, "static"))
        row.append(cell(df, ds, bb, "aci", 0.01))
        row.append(cell(df, ds, bb, "qt", 0.05))
        row.append(cell(df, ds, bb, "pi", 0.05))
        print("| " + " | ".join(row) + " |")
    print()
    print("**Table A1**")
    cc = pd.read_csv(os.path.join(BASE, "cell_convergence.csv"), encoding="utf-8-sig")
    print("| Combination | method | cell p5 / p50 / p95 | cell s.d. | L3 | L4big | L4shape |")
    print("|---|---|---|---|---|---|---|")
    for combo in cc.combo.unique():
        for _, r in cc[cc.combo == combo].iterrows():
            print(f"| {combo} | {r.method} | {r.cell_p5:.3f} / {r.cell_p50:.3f} / "
                  f"{r.cell_p95:.3f} | {r.cell_std:.4f} | {r.L3:.4f} | "
                  f"{r.L4big:.4f} | {r.L4shape:.4f} |")


if __name__ == "__main__":
    main()
