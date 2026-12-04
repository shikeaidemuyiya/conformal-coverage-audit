"""C1 漂移对照（v4 §11.2）：数据级注入漂移 → static vs ACI 的覆盖率表现。

设计（实验设计v4 §4 漂移两种式）：
  - t0 = 测试段起点 11520；校准段在 t0 之前，保持干净（部署现实：漂移发生在部署后）。
  - kind: abrupt（部署突变）/ gradual（ramp=336 点线性爬升）。
  - strength ∈ {0, 0.5, 1.0, 2.0}，单位 = 干净校准段预测残差的 pooled std（部署前已知）。
  - 骨干只训练一次（干净训练段，Fix2）；漂移只改变测试段输入与真值。
输出：
  results/c1_drift.csv    每 (kind, strength, method, gamma, level) 的边际覆盖/L1/L4/联合/Winkler
  results/fig2_drift.png  95% 水平边际覆盖 vs 强度（static vs ACI×3γ，两 panel）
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
                               inject_drift, load_etth1, load_cache,
                               make_windows, static_conformal_cellwise)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "ETTh1.csv")
CACHE = os.path.join(BASE, "cache", "etth1_forecasts.npz")
OUT = os.path.join(BASE, "results")

T0 = ETTH1_SPLITS["test"][0]
STRENGTHS = [0.0, 0.5, 1.0, 2.0]
KINDS = ["abrupt", "gradual"]
ALPHAS = {"80": 0.20, "90": 0.10, "95": 0.05}
ACI_BUFFER = 500


def main():
    os.makedirs(OUT, exist_ok=True)
    series = load_etth1(DATA)

    # 骨干一次训练（干净训练段）；测试段预测按漂移情景重算
    if not os.path.exists(CACHE):
        raise SystemExit("先跑 run_etth1.py 生成缓存")
    cache = load_cache(CACHE)
    win_start = cache["win_start"]

    Xtr, Ytr = make_windows(series, *ETTH1_SPLITS["train"], LOOKBACK, HORIZON)
    model = DLinearRidge().fit(Xtr, Ytr)

    # 干净校准分数 + σ 单位（部署前已知量）
    Xcal, Ycal = make_windows(series, *ETTH1_SPLITS["cal"], LOOKBACK, HORIZON)
    pcal = model.predict(Xcal)
    cal_scores = np.abs(Ycal - pcal).transpose(0, 2, 1)  # (Ncal, C, H)
    sigma_unit = float(np.std(cal_scores))
    print(f"sigma_unit (clean cal residual std) = {sigma_unit:.4f}")

    rows = []
    fig_data = {}  # (kind) -> {method_label: [cov per strength]} at 95%
    for kind in KINDS:
        for s in STRENGTHS:
            if s == 0.0:
                drifted, y_pred, y_true = series, cache["y_pred"], cache["y_true"]
            else:
                drifted = inject_drift(series, T0, sigma_unit, s, kind=kind)
                Xte, Yte = make_windows(drifted, *ETTH1_SPLITS["test"], LOOKBACK, HORIZON)
                y_pred = model.predict(Xte).transpose(0, 2, 1)
                y_true = Yte.transpose(0, 2, 1)
            # ex-ante 桶：窗口起点前 48 点 std（漂移后序列），边界来自干净训练段
            buckets_wc = exante_buckets(drifted, win_start)
            buckets_full = np.repeat(buckets_wc[:, :, None], HORIZON, axis=2)
            marg0 = 1.0  # placeholder

            for lname, alpha in ALPHAS.items():
                # static
                lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, alpha)
                cov = (y_true >= lo) & (y_true <= hi)
                lad = coverage_gap_ladder(cov, buckets=buckets_full, alpha=alpha)
                rows.append(dict(kind=kind, strength=s, method="static", gamma="", level=lname,
                                 marg=round(float(cov.mean()), 4),
                                 **{k: round(v, 4) for k, v in lad.items()},
                                 joint=round(joint_coverage(cov), 4),
                                 winkler=round(winkler(y_true, lo, hi, alpha), 2),
                                 width=round(float(np.mean(hi - lo)), 3)))
                if lname == "95":
                    fig_data.setdefault("static", {"abrupt": [], "gradual": []})
                    fig_data["static"][kind].append((s, float(cov.mean())))

                # ACI × 3γ（Fix4）
                for g in ACI_GAMMAS:
                    lo_a, hi_a, info = aci_cellwise(y_true, y_pred, cal_scores, alpha, gamma=g,
                                                    buffer=ACI_BUFFER)
                    cov_a = (y_true >= lo_a) & (y_true <= hi_a)
                    lad_a = coverage_gap_ladder(cov_a, buckets=buckets_full, alpha=alpha)
                    rows.append(dict(kind=kind, strength=s, method="aci", gamma=g, level=lname,
                                     marg=round(float(cov_a.mean()), 4),
                                     **{k: round(v, 4) for k, v in lad_a.items()},
                                     joint=round(joint_coverage(cov_a), 4),
                                     winkler=round(winkler(y_true, lo_a, hi_a, alpha), 2),
                                     width=round(float(np.mean(hi_a - lo_a)), 3),
                                     floor_hit=round(info["floor_hit_rate"], 4)))
                    if lname == "95":
                        fig_data.setdefault(f"aci_g{g}", {"abrupt": [], "gradual": []})
                        fig_data[f"aci_g{g}"][kind].append((s, float(cov_a.mean())))
            print(f"done {kind} s={s}")

    keys = ["kind", "strength", "method", "gamma", "level", "marg", "L0", "L1", "L2", "L3",
            "L4", "joint", "winkler", "width", "floor_hit"]
    with open(os.path.join(OUT, "c1_drift.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print("saved:", os.path.join(OUT, "c1_drift.csv"))

    # 图 2：95% 边际覆盖 vs 强度
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        nominal = 0.95
        for ax, kind in zip(axes, KINDS):
            for label, d in fig_data.items():
                pts = sorted(d[kind])
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        marker="o", label=label)
            ax.axhline(nominal, color="gray", ls="--", lw=1, label="nominal")
            ax.set_xlabel(f"drift strength ({kind}, σ units)")
            ax.set_title(f"{kind}, nominal 95%")
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("marginal coverage")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig2_drift.png"), dpi=150)
        print("saved:", os.path.join(OUT, "fig2_drift.png"))
    except Exception as e:
        print("plot skipped:", e)

    # 摘要：95% 水平关键行
    print("\n=== 95% summary (marg | L4) ===")
    for r in rows:
        if r["level"] == "95":
            g = f" γ={r['gamma']}" if r["method"] == "aci" else ""
            print(f"{r['kind']:<8} s={r['strength']:<4} {r['method']}{g:<6} "
                  f"marg={r['marg']:.3f} L1={r['L1']:.3f} L4={r['L4']:.3f} "
                  f"wink={r['winkler']:.1f}")


if __name__ == "__main__":
    main()
