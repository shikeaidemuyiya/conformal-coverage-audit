"""可部署选型表（评审 §6.3：去掉 oracle 键）。

选择键改为部署前可观测量：把校准段切成 A（前 80%，定 conformal 分位数）
与 B（后 20%，评估）。每个 (ds, bb, level, method) 报：
  cal_marg_gap / cal_width / cal_L4 —— B 段上的边际缺口、平均宽度、最大组缺口
  test_marg_gap / test_L4           —— 测试段 oracle 值（验证列）
选型规则（可观测）：cal_marg_gap ≤ 0.02 的方法中取 cal_L4 最小者。
末尾输出 cal_L4 与 test L4 的 Spearman 相关（选型键有效性）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ALPHAS
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS,
                               ETTM2_SPLITS, aci_cellwise, exante_buckets,
                               load_cache)

BASE = os.path.dirname(os.path.abspath(__file__))
GAMMAS = (0.01, 0.05, 0.2)

SPLITS = {
    "etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
    "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
    "electricity": {"train": (0, 18412), "cal": (18412, 21444), "test": (21444, 26304)},
}
COMBOS = sorted({(ds, bb) for ds in SPLITS for bb in ("dlinear", "patchtst")
                 if os.path.exists(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))})
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv"}


def load_series(ds):
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    from cp_audit.protocol import load_ett
    return load_ett(path)


def l4_gap(covered: np.ndarray, ubc: np.ndarray, target: float, min_n: int = 30,
           big_only: bool = False) -> float:
    worst = 0.0
    C = covered.shape[1]
    for c in range(C):
        bc = ubc[:, c]
        for b in np.unique(bc):
            m = np.where(bc == b)[0]
            if m.size < (200 if big_only else min_n):
                continue
            for h in range(covered.shape[2]):
                worst = max(worst, abs(covered[:, c, h][m].mean() - target))
    return worst


def main():
    rows = []
    for ds, bb in COMBOS:
        cache = load_cache(os.path.join(BASE, "cache", f"{ds}_{bb}.npz"))
        series = load_series(ds)
        splits = SPLITS[ds]
        cal_lo, cal_hi = splits["cal"]
        lookback = horizon = 96
        resid = np.abs(cache["y_cal_true"] - cache["y_cal_pred"])  # (Ncal, C, H)
        pred_cal = cache["y_cal_pred"]
        Ncal = resid.shape[0]
        nA = int(0.8 * Ncal)
        scores_A, resid_B, pred_B = resid[:nA], resid[nA:], pred_cal[nA:]
        win_cal = np.arange(cal_lo + lookback, cal_hi - horizon + 1)
        ubc = exante_buckets(series, win_cal[nA:], splits=splits)
        NB = resid_B.shape[0]

        # 测试段 oracle（验证列）
        test_resid = np.abs(cache["y_true"] - cache["y_pred"])
        win_test = cache["win_start"]
        ubc_te = exante_buckets(series, win_test, splits=splits)

        for alpha in sorted(set(ALPHAS.values())):
            level = int(round((1 - alpha) * 100))
            n = scores_A.shape[0]
            k = int(np.ceil((n + 1) * (1 - alpha)))
            qA = np.sort(scores_A, axis=0)[k - 1]  # (C, H)

            cov_s = np.abs(resid_B - 0) <= qA[None]  # static on B
            w_s = 2 * qA[None].repeat(NB, axis=0)

            # 测试段 static
            Ncal_te = resid.shape[0]
            kte = int(np.ceil((Ncal_te + 1) * (1 - alpha)))
            q_te = np.sort(resid, axis=0)[kte - 1]
            cov_te_s = test_resid <= q_te[None]
            w_te_s = 2 * q_te[None].repeat(test_resid.shape[0], axis=0)

            cands = [("static", None, cov_s, w_s, cov_te_s, w_te_s)]

            for g in GAMMAS:
                lo, hi, info = aci_cellwise(resid_B, np.zeros_like(resid_B),
                                            scores_A, alpha, g, buffer=500)
                cov_a = (resid_B >= lo) & (resid_B <= hi)
                w_a = hi - lo
                lo_t, hi_t, _ = aci_cellwise(cache["y_true"], cache["y_pred"],
                                             resid, alpha, g, buffer=500)
                # 注意：lo_t/hi_t 是围绕 y_pred 的带符号区间，必须对原始 y_true 判覆盖，
                # 不能用绝对残差比较（abs ≥ 0 恒 ≥ lo_t，会得到完全错误的覆盖率）
                cov_te_a = (cache["y_true"] >= lo_t) & (cache["y_true"] <= hi_t)
                w_te_a = hi_t - lo_t
                cands.append((f"aci", g, cov_a, w_a, cov_te_a, w_te_a))

            target = 1 - alpha
            for name, g, covB, wB, covT, wT in cands:
                rows.append({
                    "dataset": ds, "backbone": bb, "level": level,
                    "method": name, "gamma": g if g else "",
                    "cal_marg_gap": round(abs(covB.mean() - target), 4),
                    "cal_width": round(wB.mean(), 4),
                    "cal_L4": round(l4_gap(covB, ubc, target), 4),
                    "test_marg_gap": round(abs(covT.mean() - target), 4),
                    "test_width": round(wT.mean(), 4),
                    "test_L4": round(l4_gap(covT, ubc_te, target), 4),
                    # 第 7 轮评审 §3：条件缺口的传递性用 L4big（大组）做靶
                    "test_L4big": round(l4_gap(covT, ubc_te, target, big_only=True), 4),
                })
        print(f"{ds}/{bb} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(BASE, "results", "selection_deployable.csv"),
              index=False, encoding="utf-8-sig")

    # 可观测选型规则 vs oracle 表现
    print("\n=== 95% 选型对比（可观测规则 → oracle 表现） ===")
    for (ds, bb, level), grp in df[df.level == 95].groupby(["dataset", "backbone", "level"]):
        ok = grp[grp.cal_marg_gap <= 0.02]
        pick = (ok if len(ok) else grp).sort_values("cal_L4").iloc[0]
        print(f"{ds}/{bb}: pick {pick.method}{pick.gamma} "
              f"(cal_L4={pick.cal_L4}) → test marg_gap={pick.test_marg_gap} "
              f"test_L4big={pick.test_L4big} | oracle 最优 test_L4big={grp.test_L4big.min()}")

    # 组内秩传递（评审 §7.3：池化 ρ 混了 80/90/95 三档；按 (ds,bb,level) 组内算，
    # 每组 4 个方法，报告均值/中位/为正比例；靶换成 test_L4big）
    def within(col_a, col_b):
        rhos = []
        for _, grp in df.groupby(["dataset", "backbone", "level"]):
            if grp[col_a].nunique() > 1:
                rhos.append(sps.spearmanr(grp[col_a], grp[col_b]).statistic)
        rhos = np.array(rhos)
        return rhos
    for a, b in [("cal_width", "test_width"), ("cal_marg_gap", "test_marg_gap"),
                 ("cal_L4", "test_L4big")]:
        r = within(a, b)
        print(f"组内 Spearman({a}, {b}): n={len(r)} 组 | 均值 {np.nanmean(r):+.3f} "
              f"中位 {np.nanmedian(r):+.3f} | 为正 {(r > 0).mean() * 100:.0f}%")
    print(f"池化 Spearman(cal_width, test_width) = "
          f"{sps.spearmanr(df.cal_width, df.test_width).statistic:+.3f}")
    print(f"池化 Spearman(cal_marg_gap, test_marg_gap) = "
          f"{sps.spearmanr(df.cal_marg_gap, df.test_marg_gap).statistic:+.3f}")
    print(f"池化 Spearman(cal_L4, test_L4big) = "
          f"{sps.spearmanr(df.cal_L4, df.test_L4big).statistic:+.3f}")


if __name__ == "__main__":
    main()
