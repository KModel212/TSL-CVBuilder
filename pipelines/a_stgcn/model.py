"""Pipeline A: ST-GCN (Yan et al., AAAI 2018) with a learnable adjacency per block.

Input (N, C, T, J) from dataset.features(); output (N, num_classes) raw logits.
Each block: spatial graph conv over the fixed partition A (graph.py) plus a learnable
additive matrix B (2s-AGCN style, initialised at 0), then a temporal conv; residual.
"""

from __future__ import annotations

import torch
from torch import nn

from .dataset import IN_CHANNELS
from .graph import build


class GraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, A: torch.Tensor) -> None:
        super().__init__()
        k = A.shape[0]
        self.register_buffer("A", A)
        self.B = nn.Parameter(torch.zeros_like(A))
        self.conv = nn.Conv2d(c_in, c_out * k, 1)
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _, t, v = x.shape
        y = self.conv(x).view(n, self.k, -1, t, v)
        # out[n, c, t, i] = sum_k sum_j y[n, k, c, t, j] * adj[k, i, j]
        return torch.einsum("nkctj,kij->ncti", y, self.A + self.B)


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, A: torch.Tensor, kernel: int, stride: int,
                 dropout: float, residual: bool = True) -> None:
        super().__init__()
        self.gcn = GraphConv(c_in, c_out, A)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.tcn = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, (kernel, 1), (stride, 1), ((kernel - 1) // 2, 0)),
            nn.BatchNorm2d(c_out),
            nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.res = None
        elif c_in == c_out and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tcn(self.bn1(self.gcn(x)))
        if self.res is not None:
            y = y + self.res(x)
        return self.relu(y)


class STGCN(nn.Module):
    def __init__(self, num_classes: int, A, in_channels: int = IN_CHANNELS,
                 channels=(64, 64, 128, 128, 256, 256), temporal_kernel: int = 9,
                 dropout: float = 0.3, block_dropout: float = 0.0) -> None:
        super().__init__()
        A = torch.as_tensor(A, dtype=torch.float32)
        v = A.shape[-1]
        self.data_bn = nn.BatchNorm1d(in_channels * v)
        blocks, c_prev = [], in_channels
        for i, c in enumerate(channels):
            stride = 2 if i > 0 and c != c_prev else 1
            blocks.append(Block(c_prev, c, A, temporal_kernel, stride, block_dropout,
                                residual=i > 0))
            c_prev = c
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c_prev, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 1, 3, 2).reshape(n, c * v, t))
        x = x.view(n, c, v, t).permute(0, 1, 3, 2).contiguous()
        x = self.blocks(x)
        return self.fc(self.drop(x.mean(dim=(2, 3))))


def build_model(cfg: dict, num_classes: int) -> STGCN:
    """ST-GCN for one stream from a pipeline-A config (configs/a_stgcn.yaml)."""
    return STGCN(
        num_classes,
        build(cfg["joints"]).A,
        channels=tuple(cfg["channels"]),
        temporal_kernel=cfg["temporal_kernel"],
        dropout=cfg["dropout"],
        block_dropout=cfg.get("block_dropout", 0.0),
    )
