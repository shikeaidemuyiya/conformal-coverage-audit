"""C1b 方差漂移对照（评审 §3.2 的合成操纵修正版）。

C1（均值漂移）是 null manipulation——DLinear trend/截距支吸收 level shift，等于没漂。
C1b 改方差：t0=11520 起，绕部署前均值放大偏差 k 倍（k ∈ {1, 1.5, 2, 3}，
k=1 基线；gradual 用 ramp=336 爬升）。线性骨干无法吸收 → 预测误差 std ≈ ×k，
静态区间不变 → 覆盖应随 k 掉落；ACI 的反馈信号是 (c,h) 边际 α，看它能不能接住。

输出 results/c1b_var_drift.csv + results/fig4_var_drift.png
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.metrics import coverage_gap_ladder, joint_coverage, winkler
from cp_audit.protocol import (ACI_GAMMAS, ETTH1_SPLITS, HORIZON, LOOKBACK,
                               DLinearRidge, aci_cellwise, exante_buckets,
                               inject_var_drift, load_cache, load_etth1,
                               make_windows, static_conformal_cellwise)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "ETTh1.csv")
CACHE = os.path.join(BASE, "cache", "etth1_forecasts.npz")
OUT = os.path.join(BASE, "results")

T0 = ETTH1_SPLITS["test"][0]
KS = [1.0, 1.5, 2.0, 3.0]
ALPHAS = {"80": 0.20, "90": 0.10, "95": 0.05}
ACI_BUFFER = 500


def main():
    os.makedirs(OUT, exist_ok=True)
    series = load_etth1(DATA)
    cache = load_cache(CACHE)  # 基线（k=1）
    win_start = cache["win_start"]
    Xtr, Ytr = make_windows(series, *ETTH1_SPLITS["train"], LOOKBACK, HORIZON)
    model = DLinearRidge().fit(Xtr, Ytr)
    Xcal, Ycal = make_windows(series, *ETTH1_SPLITS["cal"], LOOKBACK, HORIZON)
    cal_scores = np.abs(Ycal - model.predict(Xcal)).transpose(0, 2, 1)

    rows = []
    fig_data = {}
    for kind in ["abrupt", "gradual"]:
        for k in KS:
            if k == 1.0:
                drifted, y_pred, y_true = series, cache["y_pred"], cache["y_true"]
            else:
                drifted = inject_var_drift(series, T0, k, ramp=336 if kind == "gradual" else 0)
                Xte, Yte = make_windows(drifted, *ETTH1_SPLITS["test"], LOOKBACK, HORIZON)
                y_pred = model.predict(Xte).transpose(0, 2, 1)
                y_true = Yte.transpose(0, 2, 1)
            buckets_wc = exante_buckets(drifted, win_start)
            buckets_full = np.repeat(buckets_wc[:, :, None], HORIZON, axis=2)

            for lname, alpha in ALPHAS.items():
                lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, alpha)
                cov = (y_true >= lo) & (y_true <= hi)
                lad = coverage_gap_ladder(cov, buckets=buckets_full, alpha=alpha, l4_min_n=200)
                rows.append(dict(kind=kind, k=k, method="static", gamma="", level=lname,
                                 marg=round(float(cov.mean()), 4),
                                 **{key: round(v, 4) for key, v in lad.items()},
                                 joint=round(joint_coverage(cov), 4),
                                 winkler=round(winkler(y_true, lo, hi, alpha), 2),
                                 width=round(float(np.mean(hi - lo)), 3)))
                if lname == "95":
                    fig_data.setdefault("static", {})
                    fig_data["static"][(kind, k)] = float(cov.mean())
                for g in ACI_GAMMAS:
                    lo_a, hi_a, info = aci_cellwise(y_true, y_pred, cal_scores, alpha,
                                                    gamma=g, buffer=ACI_BUFFER)
                    cov_a = (y_true >= lo_a) & (y_true <= hi_a)
                    lad_a = coverage_gap_ladder(cov_a, buckets=buckets_full, alpha=alpha, l4_min_n=200)
                    rows.append(dict(kind=kind, k=k, method="aci", gamma=g, level=lname,
                                     marg=round(float(cov_a.mean()), 4),
                                     **{key: round(v, 4) for key, v in lad_a.items()},
                                     joint=round(joint_coverage(cov_a), 4),
                                     winkler=round(winkler(y_true, lo_a, hi_a, alpha), 2),
                                     width=round(float(np.mean(hi_a - lo_a)), 3),
                                     floor_hit=round(info["floor_hit_rate"], 4)))
                    if lname == "95":
                        fig_data.setdefault(f"aci_g{g}", {})
                        fig_data[f"aci_g{g}"][(kind, k)] = float(cov_a.mean())
            print(f"done {kind} k={k}")

    keys = ["kind", "k", "method", "gamma", "level", "marg", "L0", "L1", "L2", "L3",
            "L4", "L4big", "joint", "winkler", "width", "floor_hit"]
    with open(os.path.join(OUT, "c1b_var_drift.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print("saved:", os.path.join(OUT, "c1b_var_drift.csv"))

    # 图 4：95% 边际覆盖 vs k（abrupt/gradual 两 panel）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, kind in zip(axes, ["abrupt", "gradual"]):
            for label, d in fig_data.items():
                pts = sorted((k, v) for (kd, k), v in d.items() if kd == kind)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=label)
            ax.axhline(0.95, color="gray", ls="--", lw=1, label="nominal")
            ax.set_xlabel(f"variance factor k ({kind})")
            ax.set_title(f"{kind}, nominal 95% (DLinear)")
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("marginal coverage")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig4_var_drift.png"), dpi=150)
        print("saved:", os.path.join(OUT, "fig4_var_drift.png"))
    except Exception as e:
        print("plot skipped:", e)

    print("\n=== 95% summary (marg | L1 | L4) ===")
    for r in rows:
        if r["level"] == "95":
            g = f" γ={r['gamma']}" if r["method"] == "aci" else ""
            print(f"{r['kind']:<8} k={r['k']:<4} {r['method']}{g:<6} "
                  f"marg={r['marg']:.3f} L1={r['L1']:.3f} L4={r['L4']:.3f} "
                  f"wink={r['winkler']:.1f}")


if __name__ == "__main__":
    main()
