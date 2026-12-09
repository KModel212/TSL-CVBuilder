"""Pipeline C models (proposal 6). Input (B, T, F) features from features.py, output (B, classes) logits.

cnn1d: per-frame embedding -> depthwise temporal conv blocks with residuals (channels last) -> mean+max pool -> classifier
gru:   per-frame embedding -> one-direction GRU (can stream frame by frame) -> last state -> classifier
Only ONNX-friendly ops are used (export_onnx.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Embed(nn.Sequential):
    def __init__(self, in_dim: int, dim: int, dropout: float) -> None:
        super().__init__(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))


class DepthwiseTemporalConv(nn.Module):
    """Depthwise conv over time on (B, T, C): the same maths as Conv1d(C, C, k, groups=C),
    written as a sum of k shifted copies. PyTorch CPU builds without oneDNN (e.g. macOS arm)
    run Conv1d 10-100x slower than this; it also exports to ONNX as pad / slice / mul / add."""

    def __init__(self, dim: int, kernel: int) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError(f"kernel must be odd, got {kernel}")
        self.kernel = kernel
        self.weight = nn.Parameter(torch.empty(dim, kernel).uniform_(-kernel**-0.5, kernel**-0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, pad = x.shape[1], self.kernel // 2
        xp = F.pad(x, (0, 0, pad, pad))
        out = xp[:, 0:t] * self.weight[:, 0]
        for k in range(1, self.kernel):
            out = out + xp[:, k : k + t] * self.weight[:, k]
        return out


class TemporalBlock(nn.Module):
    """Depthwise temporal conv -> pointwise (Linear) -> residual, on (B, T, C)."""

    def __init__(self, dim: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.dw = DepthwiseTemporalConv(dim, kernel)
        self.norm1 = nn.LayerNorm(dim)
        self.pw = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm1(self.dw(x)))
        y = self.norm2(self.pw(y))
        return self.act(x + self.drop(y))


class CNN1D(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, embed_dim: int = 192, blocks: int = 3,
                 kernel: int = 5, dropout: float = 0.3) -> None:
        super().__init__()
        self.embed = Embed(in_dim, embed_dim, dropout)
        self.blocks = nn.Sequential(*[TemporalBlock(embed_dim, kernel, dropout) for _ in range(blocks)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, F)
        h = self.blocks(self.embed(x))  # (B, T, C)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.head(self.drop(pooled))


class GRUNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, embed_dim: int = 192, hidden: int = 192,
                 layers: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.embed = Embed(in_dim, embed_dim, dropout)
        self.gru = nn.GRU(embed_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, F)
        out, _ = self.gru(self.embed(x))
        return self.head(self.drop(out[:, -1]))


def build_model(cfg: dict, in_dim: int, num_classes: int) -> nn.Module:
    name = cfg.get("model", "cnn1d")
    common = {"embed_dim": cfg.get("embed_dim", 192), "dropout": cfg.get("dropout", 0.3)}
    if name == "cnn1d":
        return CNN1D(in_dim, num_classes, blocks=cfg.get("blocks", 3), kernel=cfg.get("kernel", 5), **common)
    if name == "gru":
        g = cfg.get("gru") or {}
        return GRUNet(in_dim, num_classes, hidden=g.get("hidden", 192), layers=g.get("layers", 2), **common)
    raise ValueError(f"unknown model '{name}' (cnn1d or gru)")
