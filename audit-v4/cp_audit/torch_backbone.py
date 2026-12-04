"""torch 骨干通用包装：fit/predict 循环 + 时间顺序早停验证。

与 DLinearRidge 接口一致：fit(X:(N,L,C), Y:(N,H,C)) / predict(X) → (N,H,C)。
子类只需提供 net（nn.Module，forward: (B,L,C) → (B,H,C)）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class TorchBackbone:

    def __init__(self, net: nn.Module, epochs: int = 15, batch_size: int = 128,
                 lr: float = 1e-3, seed: int = 0, val_frac: float = 0.1,
                 patience: int = 3):
        self.net = net
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.seed, self.val_frac, self.patience = seed, val_frac, patience
        self.val_mse = float("nan")

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "TorchBackbone":
        torch.manual_seed(self.seed)
        n = X.shape[0]
        nv = max(1, int(n * self.val_frac))
        Xtr = torch.tensor(X[:-nv], dtype=torch.float32)
        Ytr = torch.tensor(Y[:-nv], dtype=torch.float32)
        Xva = torch.tensor(X[-nv:], dtype=torch.float32)
        Yva = torch.tensor(Y[-nv:], dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(Xtr.shape[0])
            for i in range(0, Xtr.shape[0], self.batch_size):
                idx = perm[i:i + self.batch_size]
                loss = ((self.net(Xtr[idx]) - Ytr[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = ((self.net(Xva) - Yva) ** 2).mean().item()
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.val_mse = best
        print(f"{type(self).__name__} trained: epochs={ep + 1} val_mse={best:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 256):
                xb = torch.tensor(X[i:i + 256], dtype=torch.float32)
                outs.append(self.net(xb))
        return torch.cat(outs).numpy()
