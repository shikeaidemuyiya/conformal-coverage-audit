"""Traffic (862 通道) 跑批：第 8 轮评审第 3 步（可选加分项）。

数据：Monash Traffic Hourly Dataset（Zenodo record 4656132，Godahewa et al. 2021）
—— 862 传感器、17,544 小时（2015-01-01 ~ 2016-12-31），与 TSLib traffic 同源同尺寸。
解析：data/traffic_hourly_dataset.zip → .tsf → data/traffic.npy (17544, 862) float32。
切分（TSLib 边界 70/20/10）：train (0,12185) / cal (12185,15692) / test (15692,17544)。

内存策略：DLinear 通道独立 → 48 通道分块；Xtr/Ytr 各约 4GB（float32，32GB 可承受）。
输出：cache/traffic_dlinear.npz + results/traffic_dlinear_ladder.csv
"""
from __future__ import annotations

import os
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import analyze_cache
from cp_audit.protocol import (LOOKBACK, HORIZON, DLinearRidge, make_windows)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "results")
CACHE_PATH = os.path.join(BASE, "cache", "traffic_dlinear.npz")
NPY_PATH = os.path.join(DATA_DIR, "traffic.npy")
SPLITS = {"train": (0, 12185), "cal": (12185, 15692), "test": (15692, 17544)}
CHUNK = 48


def parse_tsf() -> np.ndarray:
    """Monash .tsf → (T, C) float32。data 行格式 name:start:end:v1,v2,..."""
    zpath = os.path.join(DATA_DIR, "traffic_hourly_dataset.zip")
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith(".tsf")]
        assert names, z.namelist()
        with z.open(names[0]) as f:
            lines = [ln.decode("utf-8").strip() for ln in f]
    data_lines = [ln for ln in lines
                  if ln and not ln.startswith("@") and not ln.startswith("#")]
    print("tsf data lines:", len(data_lines))
    cols = []
    for ln in data_lines:
        vals = ln.rsplit(":", 1)[-1]
        cols.append(np.fromstring(vals, dtype=np.float64, sep=","))
    lens = {len(c) for c in cols}
    print("series lengths:", lens)
    assert len(lens) == 1, lens
    mat = np.stack(cols, axis=1)  # (T, C)
    np.save(NPY_PATH, mat.astype(np.float32))
    print("saved", NPY_PATH, mat.shape)
    return mat.astype(np.float32)


def load_traffic() -> np.ndarray:
    return np.load(NPY_PATH)


def build_cache_chunked(series: np.ndarray, cache_path: str) -> None:
    tr_lo, tr_hi = SPLITS["train"]
    cal_lo, cal_hi = SPLITS["cal"]
    te_lo, te_hi = SPLITS["test"]
    C = series.shape[1]
    Xtr, Ytr = make_windows(series, tr_lo, tr_hi, LOOKBACK, HORIZON)
    Xcal, Ycal = make_windows(series, cal_lo, cal_hi, LOOKBACK, HORIZON)
    Xte, Yte = make_windows(series, te_lo, te_hi, LOOKBACK, HORIZON)
    Ncal, Nte = Ycal.shape[0], Yte.shape[0]
    print(f"windows: train {Xtr.shape[0]} cal {Ncal} test {Nte}")
    pcal = np.empty((Ncal, C, HORIZON), dtype=np.float32)
    pred = np.empty((Nte, C, HORIZON), dtype=np.float32)
    t0 = time.time()
    for lo in range(0, C, CHUNK):
        hi = min(lo + CHUNK, C)
        m = DLinearRidge().fit(Xtr[:, :, lo:hi], Ytr[:, :, lo:hi])
        pcal[:, lo:hi, :] = m.predict(Xcal[:, :, lo:hi]).transpose(0, 2, 1)
        pred[:, lo:hi, :] = m.predict(Xte[:, :, lo:hi]).transpose(0, 2, 1)
        if (lo // CHUNK) % 4 == 0:
            print(f"  channels {lo}-{hi} ({time.time() - t0:.0f}s)", flush=True)
    win_start = np.arange(te_lo + LOOKBACK, te_hi - HORIZON + 1)
    np.savez_compressed(cache_path,
                        y_true=Yte.transpose(0, 2, 1).astype(np.float32),
                        y_pred=pred.astype(np.float32),
                        y_cal_true=Ycal.transpose(0, 2, 1).astype(np.float32),
                        y_cal_pred=pcal.astype(np.float32),
                        win_start=win_start)
    print("cache saved:", os.path.getsize(cache_path) / 1e6, "MB")


def main():
    if not os.path.exists(NPY_PATH):
        series = parse_tsf()
    else:
        series = load_traffic()
    print("traffic:", series.shape)
    if os.path.exists(CACHE_PATH):
        print("cache hit")
    else:
        build_cache_chunked(series, CACHE_PATH)
    from cp_audit.protocol import load_cache
    z = np.load(CACHE_PATH)
    cache = {k: z[k] for k in z.files}
    analyze_cache(cache, series, SPLITS, "traffic_dlinear", OUT, verbose=False)
    print("[traffic_dlinear] ladder written")


if __name__ == "__main__":
    main()
