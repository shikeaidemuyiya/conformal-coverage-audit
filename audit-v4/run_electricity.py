"""Electricity (LD2011-2014, 321 通道) 跑批：评审 §4 高维验证。

数据：UCI 原始 zip → LD2011_2014.txt（15min, 321 客户）→ 按 TSLib 惯例
去前 32 天、15min→1h 均值重采样 → 26,304 行 × 321。
切分（TSLib 边界，7/3/20）：train (0,18412) / cal (18412,21444) / test (21444,26304)。

内存策略（32GB 约束）：DLinear 通道独立 → 按 48 通道分块训练/预测；
缓存 float32。L4 阶梯组数 321×96×≤4 ≈ 123k，Python 循环可承受。
输出：cache/electricity_dlinear.npz + results/electricity_dlinear_ladder.csv
"""
from __future__ import annotations

import csv
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ALPHAS, cal_scores_from_cache, analyze_cache
from cp_audit.metrics import coverage_gap_ladder, joint_coverage, winkler
from cp_audit.protocol import (ACI_GAMMAS, HORIZON, LOOKBACK, DLinearRidge,
                               aci_cellwise, exante_buckets, make_windows,
                               static_conformal_cellwise)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "results")
CACHE_PATH = os.path.join(BASE, "cache", "electricity_dlinear.npz")
ELEC_SPLITS = {"train": (0, 18412), "cal": (18412, 21444), "test": (21444, 26304)}
CHUNK = 48
ACI_BUFFER = 500


def load_electricity() -> np.ndarray:
    """TSLib 标准 electricity.csv（321 通道、小时、26,304 行，2016-07~2019-07）
    → (26304, 321) float32。来源：hf-mirror thuml/Time-Series-Library（原始源
    UCI LD2011 在本网络不可达；引用仍落 UCI dataset 321，MD5 待可达网络复核）。"""
    csv_path = os.path.join(DATA_DIR, "electricity.csv")
    df = pd.read_csv(csv_path)
    return df.drop(columns=["date"]).to_numpy(dtype=np.float32)


def build_cache_chunked(series: np.ndarray, cache_path: str) -> dict:
    """分块 DLinear：fit/predict 按通道块进行，缓存 float32。"""
    tr_lo, tr_hi = ELEC_SPLITS["train"]
    cal_lo, cal_hi = ELEC_SPLITS["cal"]
    te_lo, te_hi = ELEC_SPLITS["test"]
    C = series.shape[1]
    Xtr, Ytr = make_windows(series, tr_lo, tr_hi, LOOKBACK, HORIZON)
    Xcal, Ycal = make_windows(series, cal_lo, cal_hi, LOOKBACK, HORIZON)
    Xte, Yte = make_windows(series, te_lo, te_hi, LOOKBACK, HORIZON)
    Ncal, Nte = Ycal.shape[0], Yte.shape[0]
    pcal = np.empty((Ncal, C, HORIZON), dtype=np.float32)
    pred = np.empty((Nte, C, HORIZON), dtype=np.float32)
    t0 = time.time()
    for lo in range(0, C, CHUNK):
        hi = min(lo + CHUNK, C)
        m = DLinearRidge().fit(Xtr[:, :, lo:hi], Ytr[:, :, lo:hi])
        pcal[:, lo:hi, :] = m.predict(Xcal[:, :, lo:hi]).transpose(0, 2, 1)
        pred[:, lo:hi, :] = m.predict(Xte[:, :, lo:hi]).transpose(0, 2, 1)
        print(f"  channels {lo}-{hi} done ({time.time() - t0:.0f}s)")
    win_start = np.arange(te_lo + LOOKBACK, te_hi - HORIZON + 1)
    np.savez_compressed(cache_path,
                        y_true=Yte.transpose(0, 2, 1).astype(np.float32),
                        y_pred=pred.astype(np.float32),
                        y_cal_true=Ycal.transpose(0, 2, 1).astype(np.float32),
                        y_cal_pred=pcal.astype(np.float32),
                        win_start=win_start)
    return {"y_true": Yte.transpose(0, 2, 1).astype(np.float32),
            "y_pred": pred.astype(np.float32),
            "y_cal_true": Ycal.transpose(0, 2, 1).astype(np.float32),
            "y_cal_pred": pcal.astype(np.float32),
            "win_start": win_start}


def main():
    os.makedirs(OUT, exist_ok=True)
    series = load_electricity()
    print("electricity:", series.shape)

    if os.path.exists(CACHE_PATH):
        print("cache hit")
        z = np.load(CACHE_PATH)
        cache = {k: z[k] for k in z.files}
    else:
        cache = build_cache_chunked(series, CACHE_PATH)
        print("cache built:", os.path.getsize(CACHE_PATH) / 1e6, "MB")

    rows = analyze_cache(cache, series, ELEC_SPLITS, "electricity_dlinear", OUT)

    # iTransformer 级联跑批不做（CPU 训练成本高）；如需多变量高维对照另开脚本
    print("\n=== electricity 95% 摘要 ===")
    for r in rows:
        if r["level"] == "95":
            g = f" γ={r['gamma']}" if r["method"] == "aci" else ""
            print(f"{r['method']}{g:<6} marg={r['marg']:.3f} L1={r['L1']:.3f} "
                  f"L2={r['L2']:.3f} L3={r['L3']:.3f} L4={r['L4']:.3f} joint={r['joint']}")


if __name__ == "__main__":
    main()
