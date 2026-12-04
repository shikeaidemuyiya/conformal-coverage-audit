"""分析层：给定骨干缓存 → 静态/ACI/QT/PI × 增益 × 3 水平 的 L0–L4 阶梯。

被 run_grid.py 复用。旧缓存（无 y_cal_* 键）时回退为重训 DLinear 计算校准分数。

第 13 轮评审 §2：在线校正族原来只有 ACI 一个成员，现补 QT（分位数跟踪）与
PI（P+积分），二者出自 Angelopoulos et al., NeurIPS 2023，均为 posthoc，
与 ACI 共用同一份缓存与同一次训练。
"""
from __future__ import annotations

import csv
import os

import numpy as np

from .metrics import coverage_gap_ladder, joint_coverage, winkler
from .protocol import (ACI_GAMMAS, ONLINE_GAINS, ETTH1_SPLITS, HORIZON, LOOKBACK,
                       DLinearRidge, aci_cellwise, exante_buckets,
                       make_windows, pi_cellwise, qt_cellwise,
                       static_conformal_cellwise)

ALPHAS = {"80": 0.20, "90": 0.10, "95": 0.05}
ACI_BUFFER = 500


def cal_scores_from_cache(cache: dict, series: np.ndarray, splits: dict) -> np.ndarray:
    """缓存含 y_cal_* 直接用；否则（旧 DLinear 缓存）回退重训。返回 (Ncal, C, H)。"""
    if "y_cal_true" in cache:
        return np.abs(cache["y_cal_true"] - cache["y_cal_pred"])
    model = DLinearRidge().fit(
        *make_windows(series, *splits["train"], LOOKBACK, HORIZON))
    Xcal, Ycal = make_windows(series, *splits["cal"], LOOKBACK, HORIZON)
    return np.abs(Ycal - model.predict(Xcal)).transpose(0, 2, 1)


def analyze_cache(cache: dict, series: np.ndarray, splits: dict,
                  tag: str, out_dir: str, verbose: bool = True) -> list[dict]:
    y_true, y_pred = cache["y_true"], cache["y_pred"]
    cal_scores = cal_scores_from_cache(cache, series, splits)
    buckets_wc = exante_buckets(series, cache["win_start"], splits=splits)
    buckets_full = np.repeat(buckets_wc[:, :, None], HORIZON, axis=2)

    rows = []
    # 校准粒度声明（评审 §3.4）：跨方法比较 L3 必须带这一列——
    # 静态 CP 与 ACI 都按 (c,h) 单元校准，L3 天然接近 0；per-h 校准的方法（CQR 等）吃亏。
    GRAIN = {"static": "cell (c,h)",
             "aci": "cell (c,h), adaptive alpha",
             "qt": "cell (c,h), quantile tracking",
             "pi": "cell (c,h), PI-controlled quantile"}

    def _row(method, gamma, lname, alpha, lo_, hi_, cov_, diag):
        lad_ = coverage_gap_ladder(cov_, buckets=buckets_full, alpha=alpha, l4_min_n=200)
        return dict(method=method, gamma=gamma, level=lname, grain=GRAIN[method],
                    marg=round(float(cov_.mean()), 4),
                    **{k: round(v, 4) for k, v in lad_.items()},
                    joint=round(joint_coverage(cov_), 4),
                    winkler=round(winkler(y_true, lo_, hi_, alpha), 2),
                    width=round(float(np.mean(hi_ - lo_)), 3),
                    floor_hit=diag.get("floor_hit"),
                    windup=diag.get("windup"))

    for lname, alpha in ALPHAS.items():
        lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, alpha)
        cov = (y_true >= lo) & (y_true <= hi)
        rows.append(_row("static", "", lname, alpha, lo, hi, cov, {}))
        for g in ACI_GAMMAS:
            lo_a, hi_a, info = aci_cellwise(y_true, y_pred, cal_scores, alpha, gamma=g,
                                            buffer=ACI_BUFFER)
            cov_a = (y_true >= lo_a) & (y_true <= hi_a)
            rows.append(_row("aci", g, lname, alpha, lo_a, hi_a, cov_a,
                             {"floor_hit": round(info["floor_hit_rate"], 4)}))
            if verbose:
                print(f"  [{tag}] {lname} aci γ={g} marg={rows[-1]['marg']:.3f} "
                      f"L4={rows[-1]['L4']:.3f} 触底={info['floor_hit_rate']:.3f}")
        # 在线第二族：QT（P）与 PI（P+I），同一 η 网格 ⟹ 对 I 项的匹配消融
        for meth, fn in (("qt", qt_cellwise), ("pi", pi_cellwise)):
            for g in ONLINE_GAINS:
                lo_o, hi_o, info_o = fn(y_true, y_pred, cal_scores, alpha, gain=g)
                cov_o = (y_true >= lo_o) & (y_true <= hi_o)
                rows.append(_row(meth, g, lname, alpha, lo_o, hi_o, cov_o,
                                 {"windup": round(info_o["clip_hi_rate"], 4)}))
                if verbose:
                    print(f"  [{tag}] {lname} {meth} g={g} marg={rows[-1]['marg']:.3f} "
                          f"L4={rows[-1]['L4']:.3f} 上钳={info_o['clip_hi_rate']:.3f}")

    keys = ["method", "gamma", "level", "grain", "marg", "L0", "L1", "L2", "L3", "L4",
            "L4big", "L4shape", "joint", "winkler", "width", "floor_hit", "windup"]
    path = os.path.join(out_dir, f"{tag}_ladder.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"saved: {path}")
    return rows
