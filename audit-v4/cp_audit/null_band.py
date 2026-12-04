"""Δ 零分布带 + per-group 显著性（评审 §2.1 的完整修法）。

H0 = 方法正确（每单元覆盖 1−α 且分数可交换）：对每个 (c,h) 单元用循环块 bootstrap
（块长 block，保留自相关）从校准分数重采样测试段长度序列，covered = score ≤ q̂；
所有单元联合重采样 → 跨单元 dependence 保留 → 同一组结构上计算每组的零分布。

输出（每 alpha）：
  - L0–L4 的 max 统计量：观测值 vs 零带（mean/q95/max）；
  - L4 双口径：全组（n≥min_n）与 大组（n≥l4_min_n）——防"小组机械放大"；
  - per-group BH-FDR：L3/L4 各层在 q=0.05 下的显著组数（含组间相关，bootstrap 自动按
    组大小与自相关校准每组的零分布）。
"""
from __future__ import annotations

import math

import numpy as np

from .metrics import conformal_quantile, coverage_gap_ladder
from .protocol import HORIZON, exante_buckets


def _bh_fdr_count(p: np.ndarray, q: float = 0.05) -> int:
    """BH 程序下拒绝的组数。p 无 nan。"""
    p = np.sort(p[p >= 0])
    m = p.size
    if m == 0:
        return 0
    thresh = q * np.arange(1, m + 1) / m
    ok = np.where(p <= thresh)[0]
    return int(ok.max() + 1) if ok.size else 0


def null_and_significance(cache: dict, series: np.ndarray, splits: dict,
                          alphas: list[float], M: int = 500, block: int = 48,
                          min_n: int = 30, l4_min_n: int = 200,
                          fdr_q: float = 0.05, seed: int = 0) -> list[dict]:
    y_true, y_pred = cache["y_true"], cache["y_pred"]  # (N, C, H)
    N, C, H = y_true.shape
    cal_scores = np.abs(cache["y_cal_true"] - cache["y_cal_pred"])  # (Ncal, C, H)
    Ncal = cal_scores.shape[0]
    bwc = exante_buckets(series, cache["win_start"], splits=splits)
    buckets_full = np.repeat(bwc[:, :, None], H, axis=2)  # (N, C, H)

    rng = np.random.default_rng(seed)
    nblocks = math.ceil(N / block)

    rows = []
    for alpha in alphas:
        target = 1.0 - alpha
        # 每单元 conformal 分位数 + 观测 covered（静态 CP 全缓冲）
        qhat = np.empty((C, H))
        cov_obs = np.empty((N, C, H), dtype=bool)
        for c in range(C):
            for h in range(H):
                q, solvable = conformal_quantile(cal_scores[:, c, h], alpha)
                if not solvable:
                    raise RuntimeError(f"cell ({c},{h}) 分位数不可解")
                qhat[c, h] = q
                cov_obs[:, c, h] = np.abs(y_true[:, c, h] - y_pred[:, c, h]) <= q

        # 观测 max 统计量（与 ladder 同口径）+ L4 双口径组结构
        obs = coverage_gap_ladder(cov_obs, buckets=buckets_full, alpha=alpha)
        obs_big = coverage_gap_ladder(
            cov_obs, buckets=buckets_full, alpha=alpha, min_n=l4_min_n)

        # 组结构与观测组缺口
        l4_masks_small, l4_obs_small, l4_masks_big, l4_obs_big = [], [], [], []
        for c in range(C):
            for h in range(H):
                b = buckets_full[:, c, h]
                for ub in np.unique(b):
                    m = np.where(b == ub)[0]
                    gap = abs(cov_obs[m, c, h].mean() - target)
                    if m.size >= min_n:
                        l4_masks_small.append((c, h, m))
                        l4_obs_small.append(gap)
                    if m.size >= l4_min_n:
                        l4_masks_big.append((c, h, m))
                        l4_obs_big.append(gap)
        l3_obs = np.abs(cov_obs.mean(axis=0) - target).ravel()  # (C*H,)

        # 零分布重采样：所有单元共享同一组时间索引（真正的"联合重采样"——
        # 跨单元 dependence 通过共享块保留；评审 §3 指出的实现-文档不一致已修复）
        M_arr = M
        starts = rng.integers(0, Ncal, size=(M_arr, nblocks))
        idx = (starts[:, :, None] + np.arange(block)) % Ncal
        idx = idx.reshape(M_arr, -1)[:, :N]  # (M, N) 共享索引
        l3_null = np.empty((C * H, M_arr))
        l4_null_small = np.empty((len(l4_masks_small), M_arr))
        l4_null_big = np.empty((len(l4_masks_big), M_arr))
        cell_means = np.empty((C, H, M_arr))
        for c in range(C):
            for h in range(H):
                scores = cal_scores[:, c, h]
                q = qhat[c, h]
                covered = scores[idx] <= q  # (M, N)
                cell_means[c, h] = covered.mean(axis=1)
                l3_null[c * H + h] = covered.mean(axis=1)
                for gi, (gc, gh, m) in enumerate(l4_masks_small):
                    if gc == c and gh == h:
                        l4_null_small[gi] = covered[:, m].mean(axis=1)
                for gi, (gc, gh, m) in enumerate(l4_masks_big):
                    if gc == c and gh == h:
                        l4_null_big[gi] = covered[:, m].mean(axis=1)

        # 各层零分布 Δ (M,)
        lad = {
            "L0": np.abs(cell_means.mean(axis=(0, 1)) - target),
            "L1": np.abs(cell_means.mean(axis=0) - target).max(axis=0),
            "L2": np.abs(cell_means.mean(axis=1) - target).max(axis=0),
            "L3": np.abs(l3_null - target).max(axis=0),
        }
        obs_map = {"L0": obs["L0"], "L1": obs["L1"], "L2": obs["L2"],
                   "L3": obs["L3"], "L4": obs["L4"], "L4big": obs_big["L4"]}

        # per-group p 值 + FDR。
        # 中心化：per-group 零分布减去自身均值，剔除 cal→test 全局偏移（L0 捕捉的成分）
        # 与有限样本分位数位置的微小偏置（(n−k+1)/n ≈ α−1/n），使条件层 p 值只对细结构敏感。
        def centered_p(null_gaps: np.ndarray, obs_gaps: np.ndarray) -> np.ndarray:
            cent = null_gaps - null_gaps.mean(axis=1, keepdims=True)
            return (1.0 + (np.abs(cent) >= np.abs(obs_gaps)[:, None]).sum(axis=1)) / (M_arr + 1)

        p3 = centered_p(l3_null, l3_obs)
        p4s = centered_p(l4_null_small, np.array(l4_obs_small))
        p4b = centered_p(l4_null_big, np.array(l4_obs_big))

        def summarize(level, null_arr, o, n_groups, min_g, max_g, n_sig):
            return dict(alpha=alpha, level=level, obs=round(float(o), 4),
                        null_mean=round(float(null_arr.mean()), 4),
                        null_q95=round(float(np.quantile(null_arr, 0.95)), 4),
                        null_max=round(float(null_arr.max()), 4),
                        n_groups=n_groups, min_group_n=min_g, max_group_n=max_g,
                        n_sig_fdr=n_sig)

        rows.append(summarize("L0", lad["L0"], obs_map["L0"], 1, N * C * H, N * C * H, ""))
        rows.append(summarize("L1", lad["L1"], obs_map["L1"], H, N * C, N * C, ""))
        rows.append(summarize("L2", lad["L2"], obs_map["L2"], C, N * H, N * H, ""))
        rows.append(summarize("L3", lad["L3"], obs_map["L3"], C * H, N, N,
                              _bh_fdr_count(p3, fdr_q)))
        rows.append(summarize("L4", np.abs(l4_null_small - target).max(axis=0),
                              obs_map["L4"], len(l4_obs_small), min_n,
                              int(max(m.size for _, _, m in l4_masks_small)),
                              _bh_fdr_count(p4s, fdr_q)))
        rows.append(summarize("L4big", np.abs(l4_null_big - target).max(axis=0),
                              obs_map["L4big"], len(l4_obs_big), l4_min_n,
                              int(max(m.size for _, _, m in l4_masks_big)),
                              _bh_fdr_count(p4b, fdr_q)))
    return rows
