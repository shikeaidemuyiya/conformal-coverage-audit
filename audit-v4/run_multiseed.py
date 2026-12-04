"""第 14 轮 P1-1 多 seed 复验：torch 骨干组合 × seeds {1,2} 重训 + 审计重放。

DLinear 为闭式岭回归（确定性），seed 只影响 torch 骨干，故复验范围 = 10 个 torch 组合：
  ETT×4 × {PatchTST, iTransformer} + electricity/iTransformer + traffic/iTransformer
每 (combo, seed)：重训 → cal/test 预测 → 静态 conformal + 零带（block 384 主口径，
M 与主口径一致：ETT 500 / 高维 200）→ 提取 L0 / L3 / L4big 的 obs、q95、verdict、FDR share、RMSE。
seed 0 基线从 grid_summary_95.csv 与 null_band_robust.csv 读入对比。

输出：results/multiseed.csv（增量落盘）+ 结尾汇总打印。
用法：python run_multiseed.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import ALPHAS, exante_buckets
from cp_audit.itransformer import ITransformerBackbone
from cp_audit.null_band import null_and_significance
from cp_audit.patchtst import PatchTSTBackbone
from cp_audit.protocol import (ETTH1_SPLITS, ETTH2_SPLITS, ETTM1_SPLITS, ETTM2_SPLITS,
                               build_cache, load_ett)

BASE = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"etth1": ETTH1_SPLITS, "etth2": ETTH2_SPLITS,
          "ettm1": ETTM1_SPLITS, "ettm2": ETTM2_SPLITS,
          "electricity": {"train": (0, 18412), "cal": (18412, 21444),
                          "test": (21444, 26304)},
          "traffic": {"train": (0, 12185), "cal": (12185, 15692),
                      "test": (15692, 17544)}}
DATA = {"etth1": "ETTh1.csv", "etth2": "ETTh2.csv", "ettm1": "ETTm1.csv",
        "ettm2": "ETTm2.csv", "electricity": "electricity.csv",
        "traffic": "traffic.npy"}
TORCH_COMBOS = [f"{ds}_{bb}" for ds in ["etth1", "etth2", "ettm1", "ettm2"]
                for bb in ["patchtst", "itransformer"]] + \
               ["electricity_itransformer", "traffic_itransformer"]
SEEDS = [1, 2]
BLOCK = 384


def load_series(ds):
    path = os.path.join(BASE, "data", DATA[ds])
    if ds == "traffic":
        return np.load(path)
    if ds == "electricity":
        return pd.read_csv(path).drop(columns=["date"]).to_numpy(dtype=np.float32)
    return load_ett(path)


def make_backbone(bb, seed):
    import torch
    torch.manual_seed(seed)  # net 初始化（pos embedding 等）也受 seed 控制
    if bb == "patchtst":
        b = PatchTSTBackbone()
    else:
        b = ITransformerBackbone()
    b.seed = seed  # TorchBackbone 的 **net_kw 不收 seed，构造后再设
    return b


def replay(cache, series, ds):
    alpha = ALPHAS["95"]
    rows = null_and_significance(cache, series, SPLITS[ds], alphas=[alpha],
                                 M=500 if ds.startswith("ett") else 200,
                                 block=BLOCK, seed=0)
    y, yp = cache["y_true"], cache["y_pred"]
    rmse = float(np.sqrt(((y - yp) ** 2).mean()))
    out = {"rmse": round(rmse, 4)}
    for r in rows:
        lv = r["level"]
        if lv in ("L0", "L3", "L4big"):
            out[f"{lv}_obs"] = r["obs"]
            if lv != "L0":
                out[f"{lv}_q95"] = r["null_q95"]
                out[f"{lv}_verdict"] = "out" if r["obs"] > r["null_q95"] else "in"
                out[f"{lv}_fdr"] = round(r["n_sig_fdr"] / r["n_groups"], 3)
    return out


def main():
    out = os.path.join(BASE, "results", "multiseed.csv")
    done = set()
    if os.path.exists(out):
        done = set(map(tuple, pd.read_csv(out)[["combo", "seed"]].values.tolist()))
    all_rows = []
    for combo in TORCH_COMBOS:
        ds, bb = combo.split("_", 1)
        series = load_series(ds)
        for seed in SEEDS:
            if (combo, seed) in done:
                print(f"skip {combo} s{seed}", flush=True)
                continue
            print(f"=== {combo} seed={seed} ===", flush=True)
            ck_path = os.path.join(BASE, "cache", f"{combo}_s{seed}.npz")
            cache = build_cache(series, ck_path, splits=SPLITS[ds],
                                backbone=make_backbone(bb, seed))
            row = {"combo": combo, "seed": seed, **replay(cache, series, ds)}
            all_rows = [row]
            new = pd.DataFrame(all_rows)
            if os.path.exists(out):
                old = pd.read_csv(out)
                old = old[~((old["combo"] == combo) & (old["seed"] == seed))]
                new = pd.concat([old, new], ignore_index=True)
            new.to_csv(out, index=False, encoding="utf-8-sig")
            print("  " + "  ".join(f"{k}={v}" for k, v in row.items()
                                   if k not in ("combo", "seed")), flush=True)
    # 汇总：与 seed 0 对比
    df = pd.read_csv(out)
    grid = pd.read_csv(os.path.join(BASE, "results", "grid_summary_95.csv"))
    nb = pd.read_csv(os.path.join(BASE, "results", "null_band_robust.csv"))
    print("\n=== seed0 vs seed1/2 (torch combos) ===")
    for combo in TORCH_COMBOS:
        ds = combo.split("_", 1)[0]
        g = grid[(grid.dataset == ds) & (grid.backbone == "iT" if False else True)]
        # seed0 基线直接从 null_band_robust（block 384）与 grid 提取
        nb384 = nb[(nb.dataset == ds) & (nb.backbone == ("PatchTST" if "patchtst" in combo else "iTransformer"))
                   & (nb.block == BLOCK) & (nb["alpha"] == 0.05)]
        l3_0 = nb384[nb384.level == "L3"].iloc[0]
        l4_0 = nb384[nb384.level == "L4big"].iloc[0]
        sub = df[df.combo == combo]
        print(f"{combo}: L3 obs s1/s2 = "
              f"{sub[sub.seed==1].L3_obs.iloc[0]:.3f}/{sub[sub.seed==2].L3_obs.iloc[0]:.3f} "
              f"(s0 {l3_0.obs:.3f}, q95 {l3_0.null_q95:.3f}); verdict "
              f"{sub.L3_verdict.tolist()} vs s0 {'out' if l3_0.obs > l3_0.null_q95 else 'in'}; "
              f"L4big verdict {sub.L4big_verdict.tolist()} vs s0 {'out' if l4_0.obs > l4_0.null_q95 else 'in'}; "
              f"FDR L3 {sub.L3_fdr.tolist()} vs s0 {l3_0.n_sig_fdr}/{l3_0.n_groups}; "
              f"RMSE {sub[sub.seed==1].rmse.iloc[0]:.4f}/{sub[sub.seed==2].rmse.iloc[0]:.4f}")


if __name__ == "__main__":
    main()
