"""协议层：数据切分、窗口化、DLinear 型线性骨干、缓存、ex-ante 分桶、漂移注入、CP 方法。

铁律（v4 §4）：
- 切分时间顺序三分、严格不重叠，索引写死：ETTh1 = (0,8640)/(8640,11520)/(11520,14400)，12/4/4 月。
- 分桶必须 ex-ante（用 t 之前 48 点的 std），边界取训练段分位数；严禁实现值分桶。
- 漂移两种设计（突变型/部署型），强度用归一化单位（基线预测误差 std = 1σ）。
- 方法预算声明：Fix2 —— "预测只算一次"仅适用于 post-hoc；EnbPI 类自带集成训练。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------- 配置 ----------
LOOKBACK = 96
HORIZON = 96
ETTH1_SPLITS = {"train": (0, 8640), "cal": (8640, 11520), "test": (11520, 14400)}
# ETT 家族：小时采样同 ETTh1；15 分钟采样索引 ×4。12/4/4 月等价切分。
ETTH2_SPLITS = ETTH1_SPLITS
ETTM1_SPLITS = {"train": (0, 34560), "cal": (34560, 46080), "test": (46080, 57600)}
ETTM2_SPLITS = ETTM1_SPLITS
DATASETS = {"ETTh1": ETTH1_SPLITS, "ETTh2": ETTH2_SPLITS,
            "ETTm1": ETTM1_SPLITS, "ETTm2": ETTM2_SPLITS}
ETT_COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
MA_KERNEL = 25  # DLinear 移动平均核

# 方法预算声明（Fix2）。posthoc=True 才可复用统一缓存。
METHOD_BUDGETS = {
    "static": {"posthoc": True},
    "aci": {"posthoc": True, "gamma_scan": [0.01, 0.05, 0.2]},
    # 第 13 轮评审 §2（A 方案）：补一个非 ACI 的在线校正族。
    # QT = 分位数跟踪（P control），PI = P + 积分项，均出自
    # Angelopoulos, Candès & Tibshirani, "Conformal PID Control for Time Series
    # Prediction", NeurIPS 2023。二者都只用 err_t，纯 posthoc，与 ACI 共用同一份
    # 缓存、同一次训练。
    # gain 单位 = 该单元校准分位数的倍数（无量纲），扫描 3 档，禁止单档下结论。
    "qt": {"posthoc": True, "gain_scan": [0.01, 0.05, 0.2]},
    "pi": {"posthoc": True, "gain_scan": [0.01, 0.05, 0.2]},
    "enbpi": {"posthoc": False, "note": "bootstrap 集成训练，需单独预算，不在统一缓存上跑"},
}
ACI_GAMMAS = METHOD_BUDGETS["aci"]["gamma_scan"]  # Fix4：γ ≥ 3 档
ONLINE_GAINS = METHOD_BUDGETS["qt"]["gain_scan"]  # QT/PI 的三档无量纲增益


# ---------- 数据与窗口 ----------
def load_ett(path: str) -> np.ndarray:
    """读任意 ETT*.csv → (T, 7) float。列序 HUFL,HULL,MUFL,MULL,LUFL,LULL,OT。"""
    df = pd.read_csv(path)
    return df[ETT_COLS].to_numpy(dtype=float)


def load_etth1(path: str) -> np.ndarray:
    """向后兼容别名。"""
    return load_ett(path)


def make_windows(series: np.ndarray, lo: int, hi: int,
                 lookback: int = LOOKBACK, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    """[lo, hi) 段内滑窗。返回 (X: (N, lookback, C), Y: (N, horizon, C))，
    每个窗口完全落在段内，不跨切分边界。"""
    seg = series[lo:hi]
    T = seg.shape[0]
    starts = np.arange(0, T - lookback - horizon + 1)
    X = np.stack([seg[s:s + lookback] for s in starts])
    Y = np.stack([seg[s + lookback:s + lookback + horizon] for s in starts])
    return X, Y


# ---------- 骨干（DLinear 型，闭式岭回归，通道独立） ----------
def _moving_avg(x: np.ndarray, kernel: int = MA_KERNEL) -> np.ndarray:
    """沿时间轴滑动平均（边界用 zeros padding，同 DLinear）。x: (..., T)。"""
    pad = kernel // 2
    xp = np.pad(x, ([(0, 0)] * (x.ndim - 1) + [(pad, pad)]), mode="constant")
    # 用 cumsum 实现任意尾部维度的滑动均值
    cs = np.cumsum(xp, axis=-1)
    cs = np.concatenate([np.zeros_like(cs[..., :1]), cs], axis=-1)
    return (cs[..., kernel:] - cs[..., :-kernel]) / kernel


class DLinearRidge:
    """通道独立 DLinear：trend/seasonal 两支线性映射，岭回归闭式解。

    fit: X (N, lookback, C) → Y (N, horizon, C)
    predict: X (N, lookback, C) → Ŷ (N, horizon, C)
    """

    def __init__(self, lam: float = 1.0, kernel: int = MA_KERNEL):
        self.lam = lam
        self.kernel = kernel
        self.W_trend = None
        self.W_seas = None

    def _decompose(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        trend = _moving_avg(x, self.kernel)
        return trend, x - trend

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "DLinearRidge":
        N, L, C = X.shape
        _, H = Y.shape[0], Y.shape[1]
        Xt, Xs = self._decompose(X)
        Yt, Ys = self._decompose(Y)
        # 通道独立：每通道 X(c): (N, L) → Y(c): (N, H)
        # 设计矩阵加截距列
        G_t = Xt.transpose(2, 0, 1).reshape(C, N, L)
        G_s = Xs.transpose(2, 0, 1).reshape(C, N, L)
        T_t = Yt.transpose(2, 0, 1).reshape(C, N, H)
        T_s = Ys.transpose(2, 0, 1).reshape(C, N, H)
        self.W_trend = np.stack([self._ridge(G_t[c], T_t[c]) for c in range(C)])
        self.W_seas = np.stack([self._ridge(G_s[c], T_s[c]) for c in range(C)])
        return self

    def _ridge(self, Xf: np.ndarray, Yf: np.ndarray) -> np.ndarray:
        """Xf (N,L), Yf (N,H) → W (L+1, H)（含截距）。"""
        N, L = Xf.shape
        D = np.concatenate([Xf, np.ones((N, 1))], axis=1)
        A = D.T @ D + self.lam * np.eye(L + 1)
        return np.linalg.solve(A, D.T @ Yf)

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xt, Xs = self._decompose(X)
        C = X.shape[2]
        out = np.empty((X.shape[0], self.W_trend.shape[2], C))
        for c in range(C):
            dt = np.concatenate([Xt[:, :, c], np.ones((X.shape[0], 1))], axis=1)
            ds = np.concatenate([Xs[:, :, c], np.ones((X.shape[0], 1))], axis=1)
            out[:, :, c] = dt @ self.W_trend[c] + ds @ self.W_seas[c]
        return out


# ---------- 缓存 ----------
def build_cache(series: np.ndarray, cache_path: str,
                lookback: int = LOOKBACK, horizon: int = HORIZON,
                splits: dict | None = None, backbone=None) -> dict:
    """训练骨干 → 生成测试段预测 → 写 npz 缓存（唯一需要"训练"的部分）。

    splits 默认 ETTH1_SPLITS；backbone 默认 DLinearRidge（须有 fit/predict 接口，
    fit(X:(N,L,C), Y:(N,H,C)) → predict(X) → (N,H,C)）。

    返回缓存 dict：y_true (N,C,H), y_pred (N,C,H), win_start (N,)
    """
    if splits is None:
        splits = ETTH1_SPLITS
    if backbone is None:
        backbone = DLinearRidge()
    tr_lo, tr_hi = splits["train"]
    cal_lo, cal_hi = splits["cal"]
    te_lo, te_hi = splits["test"]
    Xtr, Ytr = make_windows(series, tr_lo, tr_hi, lookback, horizon)
    Xcal, Ycal = make_windows(series, cal_lo, cal_hi, lookback, horizon)
    Xte, Yte = make_windows(series, te_lo, te_hi, lookback, horizon)
    backbone.fit(Xtr, Ytr)
    pcal = backbone.predict(Xcal)
    pred = backbone.predict(Xte)
    win_start = np.arange(te_lo + lookback, te_hi - horizon + 1)
    # 统一布局为 (N, C, H)：Y/pred 原生是 (N, H, C)
    np.savez_compressed(cache_path, y_true=Yte.transpose(0, 2, 1),
                        y_pred=pred.transpose(0, 2, 1),
                        y_cal_true=Ycal.transpose(0, 2, 1),
                        y_cal_pred=pcal.transpose(0, 2, 1),
                        win_start=win_start)
    return {"y_true": Yte.transpose(0, 2, 1), "y_pred": pred.transpose(0, 2, 1),
            "y_cal_true": Ycal.transpose(0, 2, 1), "y_cal_pred": pcal.transpose(0, 2, 1),
            "win_start": win_start}


def load_cache(cache_path: str) -> dict:
    z = np.load(cache_path)
    return {k: z[k] for k in z.files}


# ---------- ex-ante 分桶（防泄漏） ----------
def exante_buckets(series: np.ndarray, win_start: np.ndarray,
                   lookback: int = LOOKBACK, window: int = 48,
                   qs: tuple[float, ...] = (0.5, 0.8, 0.95),
                   splits: dict | None = None,
                   per_channel: bool = False) -> np.ndarray:
    """每 (窗口, 通道) 的 ex-ante 波动率桶号 (N, C)。

    用窗口起点之前 `window` 个点的 std；边界取训练段分位数。
    桶号 0..len(qs)；-1 保留（窗口前历史不足时，本数据切分下不应出现）。

    per_channel=False（协议默认）：边界用全通道池化的分位数——第 13 轮评审 §3.2
    指出这会使桶号与通道尺度强相关（见 results/l4_group_coverage.csv）；
    per_channel=True 只作 sensitivity：逐通道取自己的训练段分位数，桶号与通道尺度
    解耦，代价是高维数据集上每个通道各有一套边界。
    """
    if splits is None:
        splits = ETTH1_SPLITS
    tr_lo, tr_hi = splits["train"]
    # 训练段 trailing-48 std 分布：不物化全部窗口（高维数据集内存友好），
    # 用 sliding_window_view 直接算每个训练窗口末 48 点的 std
    seg = series[tr_lo:tr_hi]
    sw = np.lib.stride_tricks.sliding_window_view(seg, window, axis=0)  # (T-47, C, 48)
    stds_all = np.std(sw, axis=2)  # (T-47, C)
    # 训练窗口 i 的末 48 点 = seg[i+lookback-48 : i+lookback] = stds_all[i + lookback - window]
    T_seg = seg.shape[0]
    n_tr_windows = T_seg - lookback - HORIZON + 1
    offset = lookback - window
    if per_channel:
        # (len(qs), C)：逐通道边界
        bounds = np.quantile(stds_all[offset:offset + n_tr_windows], qs, axis=0)
    else:
        train_stds = stds_all[offset:offset + n_tr_windows].ravel()
        bounds = np.quantile(train_stds, qs)

    N = win_start.size
    C = series.shape[1]
    out = np.zeros((N, C), dtype=int)
    for i, s in enumerate(win_start):
        seg = series[max(0, s - window):s]
        stds = np.std(seg, axis=0)  # (C,)
        if per_channel:
            out[i] = (stds[None, :] > bounds).sum(axis=0)  # (C,)
        else:
            out[i] = np.searchsorted(bounds, stds, side="right")
    return out


# ---------- 漂移注入（两式，强度归一化单位） ----------
def inject_drift(series: np.ndarray, t0: int, sigma_unit: float,
                 strength: float, kind: str = "abrupt",
                 ramp: int = 336) -> np.ndarray:
    """返回注入漂移后的序列副本（不修改原数组）。

    kind="abrupt": 突变型，t0 后加 strength*sigma_unit 常值偏移；
    kind="gradual": 部署型，t0 起在 ramp 点内线性升到 strength*sigma_unit 后保持。
    sigma_unit = 基线预测误差的标准差（调用方先用 strength=0 跑基线得到）。
    """
    s = series.copy()
    T = s.shape[0]
    delta = np.zeros(T)
    if kind == "abrupt":
        delta[t0:] = strength * sigma_unit
    elif kind == "gradual":
        delta[t0:t0 + ramp] = np.linspace(0, strength * sigma_unit, min(ramp, T - t0))
        delta[t0 + ramp:] = strength * sigma_unit
    else:
        raise ValueError(kind)
    s += delta[:, None]
    return s


def inject_var_drift(series: np.ndarray, t0: int, k: float, ramp: int = 0) -> np.ndarray:
    """方差漂移注入（评审 §3.2：合成操纵应改变方差/相关结构，而非均值）。

    返回注入后的序列副本：t0 起每通道绕 pre-drift 均值 μ_c 放大偏差 k 倍
    （μ_c 取 t0 之前全段均值——部署前已知）。k=1 无漂移；ramp>0 时 k 在 ramp 点内线性爬升。
    线性骨干无法吸收（预测误差 std ≈ ×k），与 level shift 形成对照。
    """
    s = series.copy()
    T, C = s.shape
    mu = s[:t0].mean(axis=0)  # (C,) 部署前均值
    kk = np.full(T - t0, float(k))
    if ramp > 0:
        kk[:min(ramp, T - t0)] = np.linspace(1.0, k, min(ramp, T - t0))
    s[t0:] = mu[None, :] + kk[:, None] * (s[t0:] - mu[None, :])
    return s


# ---------- CP 方法（post-hoc，全部可从缓存重算） ----------
def static_conformal_cellwise(y_true: np.ndarray, y_pred: np.ndarray,
                              cal_scores: np.ndarray, alpha: float,
                              buffer: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """逐 (c,h) 单元 split conformal。

    cal_scores: (N_cal, C, H) 校准段绝对残差；buffer 给定时只用最后 buffer 个校准窗口。
    返回 (lo, hi)，形状同 y_true。
    """
    if buffer is not None:
        cal_scores = cal_scores[-buffer:]
    C, H = cal_scores.shape[1], cal_scores.shape[2]
    lo = np.empty_like(y_true)
    hi = np.empty_like(y_true)
    n = cal_scores.shape[0]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    for c in range(C):
        for h in range(H):
            if k > n:
                q = float("inf")
            else:
                q = float(np.quantile(cal_scores[:, c, h], k / n, method="inverted_cdf"))
            center = y_pred[:, c, h]
            lo[:, c, h] = center - q
            hi[:, c, h] = center + q
    return lo, hi


def aci_cellwise(y_true: np.ndarray, y_pred: np.ndarray,
                 cal_scores: np.ndarray, alpha: float, gamma: float,
                 buffer: int = 500) -> tuple[np.ndarray, np.ndarray, dict]:
    """逐 (c,h) ACI（Gibbs & Candès）：α_{t+1} = clip(α_t + γ(α − err_t))，滚动缓冲分位数。

    Fix4：调用方必须对 gamma 做 ≥3 档扫描，单 γ 不下结论。
    钳制：α_t ∈ [1/(m+1), 1−1/(m+1)]，保证分位数可解（v4 §6 纪律）。
    info 记录下界触底比例（"ACI α_t 触底频率"是审计诊断量，不静默）。
    """
    C, H = y_true.shape[1], y_true.shape[2]
    n = y_true.shape[0]
    m = cal_scores.shape[0]
    if buffer is not None:
        m = min(buffer, m)
    a_lo = 1.0 / (m + 1)
    a_hi = 1.0 - a_lo
    lo = np.empty_like(y_true)
    hi = np.empty_like(y_true)
    alphas = np.full((C, H), float(alpha))
    # 预排序：q_t 只依赖 k_t = ceil((m+1)(1-α_t))，对每单元排序一次即可
    sorted_cal = np.sort(cal_scores[-m:], axis=0)  # (m, C, H)
    centers = y_pred
    hit_lo = np.zeros((C, H))
    for t in range(n):
        a_t = np.clip(alphas, a_lo, a_hi)
        k_t = np.ceil((m + 1) * (1 - a_t)).astype(int)
        q = sorted_cal[np.clip(k_t, 1, m) - 1, np.arange(C)[:, None], np.arange(H)[None, :]]
        lo[t] = centers[t] - q
        hi[t] = centers[t] + q
        err_t = ((y_true[t] < lo[t]) | (y_true[t] > hi[t])).astype(float)
        raw = alphas + gamma * (alpha - err_t)
        hit_lo += (raw < a_lo)  # 原始更新越下界才计触底（钳后贴底不计）
        alphas = np.clip(raw, a_lo, a_hi)
    info = {"floor_hit_rate": float((hit_lo / n).mean())}
    return lo, hi, info


# ---------- 在线 CP 第二族：分位数跟踪（QT）与 PI（Angelopoulos et al. 2023） ----------
def cell_quantiles(cal_scores: np.ndarray, alpha: float,
                   buffer: int | None = None) -> np.ndarray:
    """每 (c,h) 单元的 split-conformal 分位数 q̂，形状 (C, H)。

    与 static_conformal_cellwise 同一有限样本公式，抽出来供在线方法做初值/尺度。
    """
    if buffer is not None:
        cal_scores = cal_scores[-buffer:]
    n = cal_scores.shape[0]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    C, H = cal_scores.shape[1], cal_scores.shape[2]
    q = np.empty((C, H))
    for c in range(C):
        for h in range(H):
            if k > n:
                q[c, h] = float("inf")
            else:
                q[c, h] = float(np.quantile(cal_scores[:, c, h], k / n,
                                            method="inverted_cdf"))
    return q


def _online_cellwise(y_true: np.ndarray, y_pred: np.ndarray,
                     cal_scores: np.ndarray, alpha: float, gain: float,
                     integral: bool, buffer: int | None = None,
                     clip: float = 20.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """逐 (c,h) 的在线分位数控制器（QT 与 PI 共用内核）。

    QT（P control）:      q_t = q_{t-1} + η (err_{t-1} − α)
    PI（P + I，本文实现）: q_t = q_{t-1} + η (err_{t-1} − α) + η · Ī_{t-1}
                           Ī_t = (1/t) Σ_{i≤t} (err_i − α)        （积分项按步数归一化）

    η = gain · q̂_cell（无损尺度：每步移动该单元自身分位数的 gain 倍）。
    两个方法共用同一 η 网格，因此 PI(g) 与 QT(g) 只差"有没有积分项"，
    构成对 I 项的匹配消融。

    与原文的差异（必须声明，不得含糊）：
    - 原文的 I 项是 r_t(S_t) = K_I tan(S_t log t / (t C_sat))，本文用按步数归一化的
      有界积分 Ī_t = S_t / t 代替（anti-windup）——作用方向一致，但超调被抑制，
      因此本文对"PI 是否比 ACI 更容易过冲"只作下界陈述。
    - 原文的 D 项是 scorecaster（需另训一个分数预测器，破坏"预测只算一次"预算），
      本文不实现，故全文称 PI，不称 PID。
    钳制 q_t ∈ [q̂/clip, clip·q̂]（ACI 用 α 钳制，此处用等价的分位数钳制）。
    """
    q0 = cell_quantiles(cal_scores, alpha, buffer)
    C, H = y_true.shape[1], y_true.shape[2]
    n = y_true.shape[0]
    q = q0.copy()
    eta = gain * q0
    lo_min, hi_max = q0 / clip, q0 * clip
    lo = np.empty_like(y_true)
    hi = np.empty_like(y_true)
    S = np.zeros((C, H))
    hit_lo = np.zeros((C, H))
    hit_hi = np.zeros((C, H))
    for t in range(n):
        lo[t] = y_pred[t] - q
        hi[t] = y_pred[t] + q
        err_t = ((y_true[t] < lo[t]) | (y_true[t] > hi[t])).astype(float)
        delta = eta * (err_t - alpha)
        if integral:
            S = S + (err_t - alpha)
            delta = delta + eta * (S / (t + 1))
        raw = q + delta
        hit_lo += (raw < lo_min)
        hit_hi += (raw > hi_max)
        q = np.clip(raw, lo_min, hi_max)
    info = {"clip_lo_rate": float((hit_lo / n).mean()),
            "clip_hi_rate": float((hit_hi / n).mean()),
            "q_rel_median": float(np.median(q / q0))}
    return lo, hi, info


def qt_cellwise(y_true: np.ndarray, y_pred: np.ndarray, cal_scores: np.ndarray,
                alpha: float, gain: float = 0.05, buffer: int | None = None,
                clip: float = 20.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """分位数跟踪（quantile tracking，P control；Angelopoulos et al., NeurIPS 2023）。"""
    return _online_cellwise(y_true, y_pred, cal_scores, alpha, gain,
                            integral=False, buffer=buffer, clip=clip)


def pi_cellwise(y_true: np.ndarray, y_pred: np.ndarray, cal_scores: np.ndarray,
                alpha: float, gain: float = 0.05, buffer: int | None = None,
                clip: float = 20.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """PI 控制（P + 归一化积分项；原文 PID 去掉 scorecaster 的 P+I 核心）。"""
    return _online_cellwise(y_true, y_pred, cal_scores, alpha, gain,
                            integral=True, buffer=buffer, clip=clip)
