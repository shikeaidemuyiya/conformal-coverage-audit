"""统一跑批：数据集 × 骨干（DLinear / PatchTST / iTransformer）→ 缓存 → L0–L4 阶梯 CSV。

用法：
  python run_grid.py                        # 全部：4 数据集 × 3 骨干
  python run_grid.py --datasets ETTh1       # 指定数据集
  python run_grid.py --backbones dlinear patchtst
  python run_grid.py --backbones itransformer   # 只跑多变量骨干

数据切分（DATASETS）：ETTh1/h2 小时索引 (0,8640)/(8640,11520)/(11520,14400)；
ETTm1/m2 15min 索引 ×4 = (0,34560)/(34560,46080)/(46080,57600)。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cp_audit.analysis import analyze_cache
from cp_audit.protocol import DATASETS, build_cache, load_cache, load_ett

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "cache")
OUT = os.path.join(BASE, "results")


def run_one(ds: str, backbone_name: str) -> None:
    splits = DATASETS[ds]
    series = load_ett(os.path.join(BASE, "data", f"{ds}.csv"))
    tag = f"{ds.lower()}_{backbone_name}"
    cache_path = os.path.join(CACHE, f"{tag}.npz")

    if os.path.exists(cache_path):
        print(f"[{tag}] cache hit")
        cache = load_cache(cache_path)
    else:
        t0 = time.time()
        if backbone_name == "dlinear":
            from cp_audit.protocol import DLinearRidge
            backbone = DLinearRidge()
        elif backbone_name == "patchtst":
            from cp_audit.patchtst import PatchTSTBackbone
            backbone = PatchTSTBackbone()
        elif backbone_name == "itransformer":
            from cp_audit.itransformer import ITransformerBackbone
            backbone = ITransformerBackbone()
        else:
            raise ValueError(backbone_name)
        cache = build_cache(series, cache_path, splits=splits, backbone=backbone)
        print(f"[{tag}] backbone trained + cached in {time.time() - t0:.1f}s")

    print(f"[{tag}] test cache: {cache['y_true'].shape}")
    rows = analyze_cache(cache, series, splits, tag, OUT)
    r95 = [r for r in rows if r["level"] == "95"]
    print(f"[{tag}] 95% 摘要: " + " | ".join(
        f"{r['method']}{'γ' + str(r['gamma']) if r['method'] == 'aci' else ''}"
        f" marg={r['marg']:.3f} L1={r['L1']:.3f} L4={r['L4']:.3f}" for r in r95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
    ap.add_argument("--backbones", nargs="*", default=["dlinear", "patchtst", "itransformer"])
    args = ap.parse_args()

    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    for ds in args.datasets:
        for bb in args.backbones:
            run_one(ds, bb)


if __name__ == "__main__":
    main()
