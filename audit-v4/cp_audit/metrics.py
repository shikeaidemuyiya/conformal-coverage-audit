"""指标层：conformal 分位数、覆盖率、联合覆盖、覆盖落差阶梯 Δ_k、Winkler、体积比。

全部纯 numpy 实现。所有分位数使用有限样本公式：
    q = sorted_scores[ceil((n+1)*(1-alpha)) - 1]   （0-based）
当 ceil((n+1)*(1-alpha)) > n 时区间不存在（返回 inf 并置 solvable=False），
调用方必须单独计数，禁止静默丢弃（v4 §6 纪律）。
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> tuple[float, bool]:
    """split conformal 有限样本分位数。返回 (q, solvable)。

    solvable=False 时 q=inf，表示该组在名义水平下不存在有限区间
    （需要 n >= 1/alpha - 1）。
    """
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n or n == 0:
        return float("inf"), False
    return float(np.sort(scores)[k - 1]), True


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """边际覆盖率。y/lo/hi 同形。"""
    covered = (y >= lo) & (y <= hi)
    return float(covered.mean())


def joint_coverage(covered: np.ndarray) -> float:
    """联合覆盖：一个窗口内所有单元都被覆盖的窗口占比。

    covered 形状 (n_windows, C, H) 布尔。
    """
    return float(covered.all(axis=(1, 2)).mean())


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    """Winkler/区间分数（越小越好）。"""
    width = hi - lo
    below = np.clip(lo - y, 0, None)
    above = np.clip(y - hi, 0, None)
    return float(np.mean(width + (2.0 / alpha) * below + (2.0 / alpha) * above))


def coverage_gap_ladder(
    covered: np.ndarray,
    buckets: np.ndarray | None = None,
    alpha: float = 0.1,
    min_n: int = 30,
    l4_min_n: int | None = None,
) -> dict[str, float]:
    """覆盖落差条件化阶梯 Δ_k（v4 §2.1）。

    covered: (n_windows, C, H) 布尔，实现覆盖。
    buckets: 可选，(n_windows, C, H) 整数 ex-ante 桶号（由窗口起点前历史计算，
        防泄漏）。-1 的位置不参与 L4。

    层定义（组内样本 = 组内 covered 元素数，< min_n 不参与判定）：
      L0 全体；L1 按 horizon（组大小 N*C）；L2 按 channel（组大小 N*H）；
      L3 按 (c,h) 单元（组大小 N）；L4 按 (c,h,bucket)（组大小 = 桶内窗口数）。
    纪律：阶梯增量不可加、不可做归因（归因走 protocol 的单因素对照）。
    """
    n, C, H = covered.shape
    out: dict[str, float] = {}

    def dev(vals: np.ndarray) -> float:
        return abs(float(vals.mean()) - (1.0 - alpha))

    # L0
    out["L0"] = dev(covered)

    # L1: 按 horizon（组内样本 N*C）
    worst = 0.0
    for h in range(H):
        if n * C >= min_n:
            worst = max(worst, dev(covered[:, :, h]))
    out["L1"] = worst

    # L2: 按 channel（组内样本 N*H）
    worst = 0.0
    for c in range(C):
        if n * H >= min_n:
            worst = max(worst, dev(covered[:, c, :]))
    out["L2"] = worst

    # L3: 按 (c,h) 单元
    worst = 0.0
    for c in range(C):
        for h in range(H):
            if n >= min_n:
                worst = max(worst, dev(covered[:, c, h]))
    out["L3"] = worst

    # L4: (c,h) × ex-ante 桶
    def _l4(threshold: int, with_shape: bool = False):
        """返回 (最差组 |cov−名义|, 最差组 |cov_group−cov_cell|)。

        第二项是"水平/形状"分解的形状项（第 13 轮评审 §2 的副产物）：
        在线校正反馈的是单元级运行误差，能把 cov_cell 拉到名义值；
        但 (c,h,b) 组相对 cov_cell 的偏差不在它的反馈里。
        单遍同时算出，避免二次遍历（高维数据集上这是主要成本）。
        """
        worst, worst_shape = 0.0, 0.0
        for c in range(C):
            for h in range(H):
                b = buckets[:, c, h]
                valid = b >= 0
                center = float(covered[:, c, h].mean()) if with_shape else 0.0
                for ub in np.unique(b[valid]):
                    idx = valid & (b == ub)
                    if int(idx.sum()) >= threshold:
                        m = float(covered[idx, c, h].mean())
                        worst = max(worst, abs(m - (1.0 - alpha)))
                        if with_shape:
                            worst_shape = max(worst_shape, abs(m - center))
        return worst, worst_shape

    if buckets is not None:
        out["L4"], _ = _l4(min_n)
        if l4_min_n is not None:
            # L4big：大组（n ≥ l4_min_n，默认 200）——小组机械放大的对照片
            out["L4big"], out["L4shape"] = _l4(l4_min_n, with_shape=True)
    else:
        out["L4"] = float("nan")
        if l4_min_n is not None:
            out["L4big"] = float("nan")
            out["L4shape"] = float("nan")

    return out


def box_ellipsoid_volume_ratio(d: int, alpha: float = 0.05) -> float:
    """解析参照：独立标准高斯残差、同等名义覆盖下 箱/椭球 体积比。

    箱: {|x_i| <= r_b}，r_b 由 (2Φ(r_b)-1)^d = 1-alpha 定；
    椭球: {||x||^2 <= r_e^2}，r_e^2 为 chi2_d 的 1-alpha 分位（Wilson-Hilferty 近似）。
    用于方法节一句话说明"高维必须联合区域且不能固定形状"（v4 §2.2）。
    """
    from statistics import NormalDist

    p_box = (1.0 - alpha) ** (1.0 / d)
    nd = NormalDist()
    lo, hi = 0.0, 6.0
    for _ in range(80):  # 二分求 r_b
        mid = (lo + hi) / 2.0
        if 2 * nd.cdf(mid) - 1 < p_box:
            lo = mid
        else:
            hi = mid
    r_b = (lo + hi) / 2.0

    # Wilson–Hilferty 近似 chi2_d 分位
    z = nd.inv_cdf(1.0 - alpha)
    r_e2 = d * (1 - 2.0 / (9 * d) + z * math.sqrt(2.0 / (9 * d))) ** 3

    from math import gamma, pi

    v_d = pi ** (d / 2) / gamma(d / 2 + 1)
    vol_box = (2 * r_b) ** d
    vol_ell = v_d * r_e2 ** (d / 2)
    return vol_box / vol_ell
