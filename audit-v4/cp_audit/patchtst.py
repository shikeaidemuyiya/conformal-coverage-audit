"""PatchTST 骨干（通道独立、patching、Transformer encoder）。torch CPU 即可。

接口与 DLinearRidge 对齐；fit/predict 循环在 TorchBackbone 基类。
实例归一化（RevIN 无仿射版）：按输入窗口自身均值/方差归一、输出反归一，
只用窗口输入信息，满足 ex-ante 纪律。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .torch_backbone import TorchBackbone


class PatchTSTNet(nn.Module):

    def __init__(self, lookback: int = 96, horizon: int = 96,
                 patch_len: int = 16, stride: int = 8,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                 d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (lookback - patch_len) // stride + 1
        self.horizon = horizon
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Linear(self.n_patches * d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, C) → (B, H, C)
        B, L, C = x.shape
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True) + 1e-5
        xn = (x - mu) / sd
        patches = xn.unfold(1, self.patch_len, self.stride)  # (B, n_p, C, patch_len)
        patches = patches.permute(0, 2, 1, 3).reshape(B * C, self.n_patches, self.patch_len)
        h = self.encoder(self.embed(patches) + self.pos)
        out = self.head(h.reshape(B * C, -1))  # (B*C, H)
        out = out.reshape(B, C, self.horizon).permute(0, 2, 1)
        return out * sd + mu  # 反归一化


class PatchTSTBackbone(TorchBackbone):

    def __init__(self, lookback: int = 96, horizon: int = 96, **net_kw):
        net = PatchTSTNet(lookback=lookback, horizon=horizon, **net_kw)
        super().__init__(net)
