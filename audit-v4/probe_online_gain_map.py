"""在线校正的"等效增益"诊断：为什么 ACI 超调、分位数跟踪不超调（第 13 轮评审 §2 的机制追问）。

ACI 在 α 空间更新：α ← α + γ(err − α)，再经校准分位数映射 q = Q(1−α)。
因此每漏检一次，分位数的实际位移是
    Δq⁺ = q(α − 0.95γ) − q(α)          （欠覆盖 → α 减小 → q 变宽）
每命中一次（过覆盖），位移是
    Δq⁻ = q(α + γα) − q(α)             （α 增大 → q 变窄）
以单元自身分位数 q̂ 归一，得到 **等效增益** g_eff = Δq / (步长 × q̂)，
单位是"每单位覆盖误差移动多少个 q̂"。

分位数跟踪（QT/PI）的增益按构造恒为 `gain`（本文 0.01/0.05/0.2），且两个方向对称。
若 ACI 的 g_eff 远大于 gain 或其上下行不对称，则 ACI 的超调是参数化问题，不是方法结论。

输出：results/online_gain_diagnostic.csv
用法：python probe_online_gain_map.py [--combos etth1_dlinear ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ACI_BUFFER, cal_scores_from_cache
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, load_cache, load_ett)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}
ALPHA = 0.05
GAMMA = 0.01


def load_series(ds):
    if ds == "traffic":
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def q_at(scores: np.ndarray, a: float, buffer: int | None = None) -> np.ndarray:
    if buffer is not None:
        scores = scores[-buffer:]
    n = scores.shape[0]
    k = int(np.ceil((n + 1) * (1 - a)))
    k = min(max(k, 1), n)
    return np.quantile(scores, k / n, axis=0, method="inverted_cdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="*", default=None)
    args = ap.parse_args()
    if args.combos:
        combos = [tuple(c.split("_", 1)) for c in args.combos]
    else:
        combos = sorted((ds, bb) for ds in SPLITS for bb in
                        ("dlinear", "itransformer")
                        if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    rows = []
    for ds, bb in combos:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        cal = cal_scores_from_cache(cache, load_series(ds), SPLITS[ds])
        q0 = q_at(cal, ALPHA, ACI_BUFFER)
        up = (q_at(cal, ALPHA - 0.95 * GAMMA, ACI_BUFFER) - q0) / (0.95 * GAMMA * q0)
        p = np.percentile(up, [10, 50, 90])
        # 凸性：α 向两侧各走同样 0.01（而不是按 ACI 的 0.95γ / γα 不对称步长），
        # 比较"变宽斜率 / 变窄斜率"。>1 表示映射在 α 处凸，ACI 的极限环偏向过宽。
        d = 0.01
        slope_up = (q_at(cal, ALPHA - d, ACI_BUFFER) - q0) / d
        slope_dn = (q0 - q_at(cal, ALPHA + d, ACI_BUFFER)) / d
        rows.append(dict(dataset=ds.upper(), backbone=bb,
                         aci_geff_p10=round(float(p[0]), 3),
                         aci_geff_median=round(float(p[1]), 3),
                         aci_geff_p90=round(float(p[2]), 3),
                         aci_geff_spread=round(float(p[2] / max(p[0], 1e-9)), 2),
                         qmap_convexity=round(float(np.median(slope_up / np.maximum(slope_dn, 1e-9))), 2),
                         qt_gain_nominal=0.05))
        print(f"[{ds}_{bb}] ACI g_eff p10/med/p90 = {p.round(2)}  "
              f"spread={p[2]/max(p[0],1e-9):.1f}x  convexity={np.median(slope_up/np.maximum(slope_dn,1e-9)):.2f}",
              flush=True)
    out = os.path.join(BASE, "results", "online_gain_diagnostic.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
