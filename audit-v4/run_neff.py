"""第 9 轮评审第 2/3 步 + 第 10 轮评审修复：n_eff 审计粒度 + 宽度缺口 + 失效二维定位图。

v2 变更（第 10 轮评审）：
  1. IACT 从"组合级中位数"改为**逐 (c,h) 单元**（Electricity 单元级 IACT 中位 40、
     max 856，21× 离散——用中位数算 n_eff 会把高 IACT 单元的 n_eff 高估 21 倍）。
     n_eff(c,h,b) = 组内窗口数 / IACT(c,h)。只会让 L4eff 更保守。
  2. n_eff ≥ 5 阈值补 2/3/5/10 扫描（l4eff_threshold_scan.csv），证明结论对阈值稳定。
  3. width_gap 单位修复：static 侧原来是全宽 2q̂、oracle 侧是半宽，比值恰好差 2 倍。
     现统一为半宽（q̂ vs oracle 半宽）。
  4. fig5 两轴改**零带归一化比 obs/q95**（块 48，95%）：原 x=L2 max / y=L4eff max
     都随"取 max 的对象个数"增长，跨数据集不可比；obs/q95 无量纲、对组数弱相关。

产物：
  results/neff_curve.csv             Δ 随 n_eff 分箱（单元级 IACT）
  results/l4eff_summary.csv          L4eff(n_eff≥5) + L4big 对照（16 组合）
  results/l4eff_threshold_scan.csv   阈值 2/3/5/10 扫描
  results/width_gap.csv              逐单元 oracle 半宽 vs static 半宽（修正后）
  results/fig5_failure_map.png       二维定位：x=L2 obs/q95, y=L4big obs/q95
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_audit.analysis import cal_scores_from_cache
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, HORIZON, exante_buckets,
                               load_cache, static_conformal_cellwise)
from run_autocorr_check import iact_per_cell

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv",
        "traffic": None}
BINS = [1, 2, 5, 10, 20, 50, 200, np.inf]
BIN_LAB = ["1-2", "2-5", "5-10", "10-20", "20-50", "50-200", "200+"]
THRESHOLDS = [2.0, 3.0, 5.0, 10.0]
ALPHA = 0.05
CHUNK = 512  # 逐单元 IACT 的列分块（控 FFT 内存）


def load_series(ds):
    if DATA[ds] is None:
        return np.load(os.path.join(BASE, "data", "traffic.npy"))
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    from cp_audit.protocol import load_ett
    return load_ett(path)


def group_gaps(cov: np.ndarray, buckets_full: np.ndarray, nominal: float):
    """返回 (cnt, gap) 逐 (c,h,bucket) 组：组内窗口数与覆盖落差。"""
    out_c, out_g = [], []
    for bk in np.unique(buckets_full):
        if bk < 0:
            continue
        m = buckets_full == bk
        cnt = m.sum(axis=0)                       # (C, H)
        ssum = (cov * m).sum(axis=0)
        out_c.append(cnt)
        out_g.append(np.abs(ssum / np.maximum(cnt, 1) - nominal))
    return np.stack(out_c), np.stack(out_g)       # (B, C, H)


def iact_per_cell_chunked(cov: np.ndarray) -> np.ndarray:
    """cov: (N, M) 二值 → 每列 IACT，列分块算（内存友好）。"""
    out = np.empty(cov.shape[1], dtype=np.float64)
    for s in range(0, cov.shape[1], CHUNK):
        out[s:s + CHUNK] = iact_per_cell(cov[:, s:s + CHUNK])
    return out


def main():
    neff_rows, l4eff_rows, scan_rows, wg_rows, map_pts = [], [], [], [], []
    combos = sorted((ds, bb) for ds in SPLITS for bb in
                    ("dlinear", "patchtst", "itransformer")
                    if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz")))
    for ds, bb in combos:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        series = load_series(ds)
        splits = SPLITS[ds]
        y_true, y_pred = cache["y_true"], cache["y_pred"]
        cal_scores = cal_scores_from_cache(cache, series, splits)
        lo, hi = static_conformal_cellwise(y_true, y_pred, cal_scores, ALPHA)
        cov = (y_true >= lo) & (y_true <= hi)
        buckets_full = np.repeat(
            exante_buckets(series, cache["win_start"], splits=splits)[:, :, None],
            HORIZON, axis=2)
        cnt, gap = group_gaps(cov, buckets_full, 1 - ALPHA)

        # 逐 (c,h) 单元 IACT（test 段 static-95% covered 序列）
        ia_unit = iact_per_cell_chunked(cov.reshape(cov.shape[0], -1))
        med = float(np.nanmedian(ia_unit))
        ia_unit = np.where(np.isfinite(ia_unit), ia_unit, med)   # 退化单元回填中位
        ia_unit = ia_unit.reshape(cnt.shape[1], cnt.shape[2])    # (C, H)
        n_eff = cnt / ia_unit[None, :, :]                        # (B, C, H)

        # Δ(n_eff) 分箱曲线（mean 与 max 双统计量；max 与 ladder/零带口径一致）
        flat_n, flat_g = n_eff.ravel(), gap.ravel()
        for i in range(len(BINS) - 1):
            m = (flat_n >= BINS[i]) & (flat_n < BINS[i + 1])
            if m.sum() == 0:
                continue
            neff_rows.append(dict(dataset=ds.upper(), backbone=bb,
                                  bin=BIN_LAB[i], n_groups=int(m.sum()),
                                  iact_median=round(med, 1),
                                  mean_gap=round(float(flat_g[m].mean()), 4),
                                  max_gap=round(float(flat_g[m].max()), 4),
                                  p90_gap=round(float(np.quantile(flat_g[m], 0.9)), 4)))

        # L4eff（max over n_eff ≥ 5 组）vs L4big（max over n ≥ 200 组，应复现 ladder）
        m_eff = flat_n >= 5.0
        l4eff = float(flat_g[m_eff].max())
        m_big = cnt.ravel() >= 200
        l4big = float(flat_g[m_big].max()) if m_big.any() else float("nan")
        l4eff_rows.append(dict(dataset=ds.upper(), backbone=bb,
                               iact_median=round(med, 1),
                               iact_p95=round(float(np.nanquantile(ia_unit, 0.95)), 1),
                               iact_max=round(float(np.nanmax(ia_unit)), 1),
                               L4big_n200=round(l4big, 4) if np.isfinite(l4big) else "",
                               L4eff_neff5=round(l4eff, 4),
                               n_groups_eff=int(m_eff.sum()),
                               n_groups_big=int(m_big.sum())))

        # 阈值扫描：L4eff 对 n_eff 阈值 2/3/5/10 的稳定性
        for thr in THRESHOLDS:
            m_t = flat_n >= thr
            scan_rows.append(dict(dataset=ds.upper(), backbone=bb,
                                  threshold=thr,
                                  L4eff=round(float(flat_g[m_t].max()), 4),
                                  n_groups=int(m_t.sum())))

        # 宽度缺口（so-what，第 10 轮修正）：逐单元 oracle 95% 半宽 vs static 半宽
        res = np.abs(y_true - y_pred)                    # (N, C, H)
        oracle_half = np.quantile(res, 1 - ALPHA, axis=0)  # (C, H)
        static_half = ((hi - lo) / 2).mean(axis=0)         # (C, H)——原为全宽 2q̂，已修
        ratio = oracle_half / np.maximum(static_half, 1e-12)
        wg_rows.append(dict(dataset=ds.upper(), backbone=bb,
                            static_halfwidth=round(float(static_half.mean()), 3),
                            oracle_halfwidth=round(float(oracle_half.mean()), 3),
                            width_ratio_median=round(float(np.median(ratio)), 3),
                            width_ratio_mean=round(float(ratio.mean()), 3),
                            width_ratio_p90=round(float(np.quantile(ratio, 0.9)), 3)))

        # 二维定位点：x = L2 obs/q95(块48)，y = L4big obs/q95(块48)，均来自零带
        map_pts.append(dict(dataset=ds.upper(), backbone=bb))
        print(f"[{ds}_{bb}] L4big(n200)={l4big:.3f} L4eff(neff5)={l4eff:.3f} "
              f"iact med/p95/max={med:.1f}/{np.nanquantile(ia_unit, 0.95):.1f}/"
              f"{np.nanmax(ia_unit):.1f} 宽度比中位={np.median(ratio):.2f}", flush=True)

    def dump(rows, name, keys):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=keys).writeheader()
            csv.DictWriter(f, fieldnames=keys).writerows(rows)
        print("saved:", name)

    dump(neff_rows, "neff_curve.csv",
         ["dataset", "backbone", "bin", "n_groups", "iact_median", "mean_gap",
          "max_gap", "p90_gap"])
    dump(l4eff_rows, "l4eff_summary.csv",
         ["dataset", "backbone", "iact_median", "iact_p95", "iact_max",
          "L4big_n200", "L4eff_neff5", "n_groups_eff", "n_groups_big"])
    dump(scan_rows, "l4eff_threshold_scan.csv",
         ["dataset", "backbone", "threshold", "L4eff", "n_groups"])
    dump(wg_rows, "width_gap.csv",
         ["dataset", "backbone", "static_halfwidth", "oracle_halfwidth",
          "width_ratio_median", "width_ratio_mean", "width_ratio_p90"])

    # fig5：二维失效定位（零带归一化比，对组数弱相关）。
    # 块 48 零带两个来源：null_band.csv（M=500，原 9 组合）优先，
    # null_band_robust.csv（M=200，补齐组合）补缺——按 (dataset,backbone,level) 去重。
    nb1 = pd.read_csv(os.path.join(OUT, "null_band.csv"))
    nb2 = pd.read_csv(os.path.join(OUT, "null_band_robust.csv"))
    nb2 = nb2[nb2["block"] == 48]
    nb = pd.concat([nb1, nb2], ignore_index=True)
    nb = nb[(np.isclose(nb["alpha"], 0.05)) & (nb["level"].isin(["L2", "L4big"]))]
    nb = nb.drop_duplicates(subset=["dataset", "backbone", "level"], keep="first")
    assert nb.groupby(["dataset", "backbone"]).size().eq(2).all(), "fig5 数据缺组合"
    piv = nb.pivot_table(index=["dataset", "backbone"], columns="level",
                         values=["obs", "null_q95"])
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=200)
    colors = {"ETTH1": "#7f8c8d", "ETTH2": "#c0392b", "ETTM1": "#d35400",
              "ETTM2": "#8e44ad", "ELECTRICITY": "#2980b9", "TRAFFIC": "#16a085"}
    for (d, bb), row in piv.iterrows():
        x = float(row[("obs", "L2")] / row[("null_q95", "L2")])
        y = float(row[("obs", "L4big")] / row[("null_q95", "L4big")])
        ax.scatter(x, y, s=70, color=colors.get(d, "k"),
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(f"{d.capitalize()}-{bb[:3]}",
                    (x, y), textcoords="offset points", xytext=(5, 4), fontsize=6.5)
    ax.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax.axvline(1.0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("横截面维度（L2：obs / 零带 q95，块 48，static 95%）")
    ax.set_ylabel("时间维度（L4big：obs / 零带 q95，块 48）")
    ax.set_title("失效类型二维定位（零带归一化，>1 = 超带）")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_failure_map.png"))
    plt.close(fig)
    print("saved: fig5_failure_map.png")


if __name__ == "__main__":
    main()
