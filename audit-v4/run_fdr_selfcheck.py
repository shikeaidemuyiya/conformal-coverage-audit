"""FDR H0 自检（评审 §6.1 排第一的漏洞）：合成数据全流程跑 BH，测误报率。

三种场景（均用真实 ETTh1 的组结构——单元/桶布局、窗口数、校准长度）：
  A. 实现自检：obs = 与零带同机制的独立 bootstrap 复本（不同 seed）
     → p 值按构造均匀 → BH FPR 应 ≈ 5%。检验中心化与 BH 实现无偏。
  B. iid 真值：cal/test 分数 iid N(0,1)，与零带块结构无关
     → 块零带高估自相关 → FPR 应 ≤ 5%（保守方向）。
  C. 功效：B 的基础上对 30% 随机单元注入覆盖缺陷（残差 ×1.5）
     → BH 应抓住 ≈30% 的单元。
每场景 K 个独立复本，报告各层 sig 比例的分布。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.null_band import null_and_significance
from cp_audit.protocol import ETTH1_SPLITS, exante_buckets, load_cache, load_etth1

BASE = os.path.dirname(os.path.abspath(__file__))
M = 500
K = 5
BLOCK = 48


def fake_cache(cal_scores: np.ndarray, resid: np.ndarray, win_start: np.ndarray) -> dict:
    """用残差冒充 y_true（y_pred=0 → |y_true−y_pred| = 残差），分数冒充校准差。
    cache 布局 (N, C, H)（null_band 约定）。"""
    return {"y_true": resid.astype(np.float32), "y_pred": np.zeros_like(resid, dtype=np.float32),
            "y_cal_true": cal_scores.astype(np.float32),
            "y_cal_pred": np.zeros_like(cal_scores, dtype=np.float32),
            "win_start": win_start}


def boot_resid(cal_scores: np.ndarray, N: int, seed: int, block: int = BLOCK) -> np.ndarray:
    """每单元共享索引的块 bootstrap 残差 (N, C, H)。block 可调（场景 D 用长块）。"""
    rng = np.random.default_rng(seed)
    Ncal = cal_scores.shape[0]
    nblocks = int(np.ceil(N / block))
    starts = rng.integers(0, Ncal, size=(nblocks * block,))
    idx = (starts[None, :] + np.arange(block)[:, None]) % Ncal  # (block, nblocks*block)
    idx = idx.T.reshape(-1)[:N]  # (N,)
    return cal_scores[idx]  # (N, C, H)


def main():
    cache = load_cache(os.path.join(BASE, "cache", "etth1_dlinear.npz"))
    series = load_etth1(os.path.join(BASE, "data", "ETTh1.csv"))
    cal_scores = np.abs(cache["y_cal_true"] - cache["y_cal_pred"])
    N, C, H = cache["y_true"].shape
    win_start = cache["win_start"]
    print(f"structure: N={N} C={C} H={H} Ncal={cal_scores.shape[0]}", flush=True)

    rng = np.random.default_rng(123)
    # 度量说明（重要）：BH 在全局 H0 下控制的是 FWER（≥1 误报的复本比例 ≈ 5%）
    # 与 FDR（有拒绝时误报占比 ≈ 5%），期望误报组数 ≈ 0——所以 A/B 场景的正确判据是
    # FWER 和"平均拒绝组数"，不是 n_sig/n_groups。
    # 场景 B 构造：测试分从每个单元自己的校准分池 iid 重采样——边际分布与 cal 完全
    # 一致（H0 成立），但无块自相关 → 检验块 48 零带对 iid 数据是否保守。
    # （此前用正态合成是错的：真实校准分重尾，边际不匹配 → 非 H0，全拒是"真发现"。）
    # 场景 D（危险方向，评审 §4）：test 用块长 384（= 零带块 48 的 8 倍）bootstrap——
    # 持续性 regime 强于零带假设 → 零带偏窄 → 预期出现假阳性。这是对"零带在两个
    # 方向上都站得住"的诚实检验：报实际误报量级，不粉饰。
    # 结果落盘 results/fdr_selfcheck.csv（评审：论文要引就得有表）。
    results = []
    for scene in ["A", "B", "C", "D"]:
        K = 20 if scene in ("A", "B") else 5
        stats = {"L3": [], "L4big": []}
        for k in range(K):
            if scene == "A":
                resid = boot_resid(cal_scores, N, seed=10_000 + k)
            elif scene == "D":
                resid = boot_resid(cal_scores, N, seed=20_000 + k, block=384)
            else:
                rid = rng.integers(0, cal_scores.shape[0], size=(N, C, H))
                resid = np.take_along_axis(
                    np.broadcast_to(cal_scores, (N, C, H)), rid, axis=0).copy()
            if scene == "C":
                shift_cells = rng.random((C, H)) < 0.30
                resid = resid * np.where(shift_cells, 1.5, 1.0)[None]
            rows = null_and_significance(fake_cache(cal_scores, resid, win_start),
                                         series, ETTH1_SPLITS, [0.05], M=M)
            for r in rows:
                if r["alpha"] == 0.05 and r["level"] in stats:
                    stats[r["level"]].append(r["n_sig_fdr"])
        print(f"scene {scene} (K={K}):", flush=True)
        for lv, v in stats.items():
            v = np.array(v)
            fwer = (v > 0).mean()
            print(f"  {lv}: FWER={fwer:.2f} 拒绝组数 mean={v.mean():.1f} "
                  f"max={v.max()}", flush=True)
            results.append({"scene": scene, "level": lv, "K": K,
                            "fwer": round(float(fwer), 3),
                            "mean_rej": round(float(v.mean()), 1),
                            "max_rej": int(v.max())})

    import csv
    path = os.path.join(BASE, "results", "fdr_selfcheck.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "level", "K", "fwer",
                                          "mean_rej", "max_rej"])
        w.writeheader()
        w.writerows(results)
    print("saved:", path, flush=True)


if __name__ == "__main__":
    main()
