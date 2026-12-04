"""iTransformer 骨干（多变量）：tokens = 通道变量，注意力跨通道。

评审 §2.3：联合覆盖诊断需要多变量骨干——通道独立骨干下联合覆盖趋 0 是结构性必然，
不能当发现。iTransformer（Liu et al. 2024）把每个通道的整段 lookback 嵌入为 token，
attention 在通道维做信息交换，输出整段 horizon 的联合预测。
RevIN 无仿射版实例归一（ex-ante，同 PatchTST）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .torch_backbone import TorchBackbone


class ITransformerNet(nn.Module):

    def __init__(self, lookback: int = 96, horizon: int = 96,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                 d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.embed = nn.Linear(lookback, d_model)
        self.pos_c = nn.Parameter(torch.randn(1, 1024, d_model) * 0.02)  # 最多 1024 通道
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, C) → (B, H, C)
        B, L, C = x.shape
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True) + 1e-5
        xn = (x - mu) / sd
        tokens = self.embed(xn.permute(0, 2, 1)) + self.pos_c[:, :C]  # (B, C, d)
        h = self.encoder(tokens)
        out = self.head(h)  # (B, C, H)
        out = out.permute(0, 2, 1)
        return out * sd + mu


class ITransformerBackbone(TorchBackbone):

    def __init__(self, lookback: int = 96, horizon: int = 96, **net_kw):
        net = ITransformerNet(lookback=lookback, horizon=horizon, **net_kw)
        super().__init__(net)
