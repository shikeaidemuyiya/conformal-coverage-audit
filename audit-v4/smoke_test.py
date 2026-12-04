"""合成数据端到端自检（v4 §7 重建版）。

只证明仪器能工作，不是结论。检查项：
1. i.i.d. 残差下 split conformal 边际覆盖 ≈ 名义水平（L0 小）；
2. 短缓冲（20 窗）@95% 仍可解（n>=19）且宽度大于全缓冲 → H2 应表述为"宽度爆炸"；
3. 异方差重分配型漂移：边际覆盖 ≈ 名义（被掩盖），L2 通道级 Δ 显著 → H1 仪器形态；
4. ACI 反馈方向正确（覆盖不掉到名义以下太多）；
5. 分位数可解性纪律：n=5 @95% 必须判 inf。
"""
from __future__ import annotations

import numpy as np

from cp_audit.metrics import conformal_quantile, coverage_gap_ladder, joint_coverage, winkler
from cp_audit.protocol import aci_cellwise, static_conformal_cellwise

rng = np.random.default_rng(0)
N_CAL, N_TEST, C, H = 2000, 2000, 6, 48


def make_iid(n: int) -> tuple[np.ndarray, np.ndarray]:
    y_true = rng.standard_normal((n, C, H))
    y_pred = np.zeros_like(y_true)  # 理想点预测：残差即噪声
    return y_true, y_pred


def run(alpha: float = 0.05):
    print(f"== smoke_test alpha={alpha} ==")
    y_true, y_pred = make_iid(N_TEST)
    y_c, y_pc = make_iid(N_CAL)
    s_c = np.abs(y_c - y_pc)

    # 1) 静态 split conformal
    lo, hi = static_conformal_cellwise(y_true, y_pred, s_c, alpha)
    covered = (y_true >= lo) & (y_true <= hi)
    ladder = coverage_gap_ladder(covered.astype(bool), alpha=alpha)
    print("  ladder:", {k: round(v, 4) for k, v in ladder.items()})
    assert ladder["L0"] < 0.02, f"L0 边际偏差过大: {ladder['L0']}"
    print(f"  joint coverage = {joint_coverage(covered.astype(bool)):.4f} (名义 {1-alpha})")
    print(f"  winkler = {winkler(y_true, lo, hi, alpha):.3f}")

    # 2) 短缓冲：可解但宽度爆炸
    lo20, hi20 = static_conformal_cellwise(y_true, y_pred, s_c, alpha, buffer=20)
    w_full = float(np.mean(hi - lo))
    w_20 = float(np.mean(hi20 - lo20))
    cov20 = float(((y_true >= lo20) & (y_true <= hi20)).mean())
    print(f"  buffer=20: width {w_20:.2f} vs full {w_full:.2f}, coverage {cov20:.3f}")
    assert w_20 > w_full * 1.05, "短缓冲宽度应大于全缓冲（高斯薄尾下增幅有限，10%+ 即可）"

    # 3) 异方差重分配漂移：一半通道 scale 0.5，另一半 2.0（平均方差近似不变）
    scale = np.where(np.arange(C) < C // 2, 0.5, 2.0)[None, :, None]
    y_true_d = scale * rng.standard_normal((N_TEST, C, H))
    y_pred_d = np.zeros_like(y_true_d)  # 骨干"适应了均值但没适应方差"
    lo_d, hi_d = static_conformal_cellwise(y_true_d, y_pred_d, s_c, alpha)
    cov_d = ((y_true_d >= lo_d) & (y_true_d <= hi_d))
    lad_d = coverage_gap_ladder(cov_d.astype(bool), alpha=alpha)
    print(f"  drift: marginal coverage {float(cov_d.mean()):.3f} (名义 {1-alpha}), "
          f"L0={lad_d['L0']:.4f}, L2={lad_d['L2']:.4f}")
    assert lad_d["L2"] > 0.15, "通道级落差应显著（H1 仪器形态）"
    assert lad_d["L2"] > 2 * lad_d["L0"], "通道级落差应显著大于边际落差（H1 掩盖形态）"

    # 4) ACI 反馈方向
    lo_a, hi_a, info_a = aci_cellwise(y_true, y_pred, s_c, alpha, gamma=0.05, buffer=500)
    cov_a = float(((y_true >= lo_a) & (y_true <= hi_a)).mean())
    print(f"  ACI(γ=0.05): coverage {cov_a:.3f}, α_t 触底率 {info_a['floor_hit_rate']:.4f}")
    assert abs(cov_a - (1 - alpha)) < 0.05, "ACI 在 i.i.d. 下应接近名义"

    # 5) 可解性纪律（conformal_quantile 的 alpha = 误覆盖水平；名义 95% → alpha=0.05）
    q, solvable = conformal_quantile(rng.random(5), 0.05)
    print(f"  n=5 @nominal95%: solvable={solvable}（期望 False，5 < 19）")
    assert not solvable

    print("== smoke_test PASS ==")


if __name__ == "__main__":
    run(0.05)
    run(0.10)
