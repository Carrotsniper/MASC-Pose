"""Adaptive Multi-scale Temporal Modelling (AMTM), the temporal graph module of MASC-Pose."""
import math

import torch
from torch import nn


class WindowSelector(nn.Module):
    """Lightweight window selector: predicts the importance weights of each scale for every joint."""

    def __init__(self, dim, num_scales=3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, num_scales),
        )

    def forward(self, x):
        """x: [B, T, J, C] -> [B, J, S]"""
        return self.mlp(x.mean(dim=1)).softmax(dim=-1)  # global average pooling over time


class STGC(nn.Module):
    """
    Sparse Temporal Graph Convolution (STGC) within a window of ``window`` frames. Each frame
    is connected to its ``top_k`` most similar frames of the same joint.
    """

    def __init__(self, dim, window, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.theta_self = nn.Linear(dim, dim)
        self.theta_nei = nn.Linear(dim, dim)
        self.norm = nn.BatchNorm1d(window)
        self.act = nn.ReLU()

        std = math.sqrt(2. / dim)
        nn.init.normal_(self.theta_self.weight, 0, std)
        nn.init.normal_(self.theta_nei.weight, 0, std)

    def _build_adj(self, x):
        # x is layer-normalised by the caller, so the inner product serves as the similarity
        similarity = x @ x.transpose(1, 2)
        threshold = similarity.topk(k=self.top_k, dim=-1)[0][..., -1:]
        adj = (similarity >= threshold).float()
        d_inv_sqrt = adj.sum(dim=-1) ** -0.5
        return d_inv_sqrt.unsqueeze(-1) * adj * d_inv_sqrt.unsqueeze(-2)

    def forward(self, x):
        """x: [N, window, C]"""
        out = self._build_adj(x) @ self.theta_nei(x) + self.theta_self(x)
        return self.act(x + self.norm(out))


class AMTM(nn.Module):
    """
    Runs one STGC per temporal scale on non-overlapping windows and fuses the results with
    joint-wise adaptive weights.

    :param scales: Window sizes in frames. Each must divide the sequence length.
    :param adaptive: If False, scales are averaged uniformly (ablation).
    """

    def __init__(self, dim, scales=(9, 27, 81), top_k=2, adaptive=True):
        super().__init__()
        self.scales = tuple(scales)
        self.window_selector = WindowSelector(dim, len(self.scales)) if adaptive else None
        self.stgc = nn.ModuleList([STGC(dim, window, top_k) for window in self.scales])

    def forward(self, x, x_norm):
        """
        x:      [B, T, J, C] features used to predict the scale weights
        x_norm: [B, T, J, C] layer-normalised features used by the graph convolutions
        """
        B, T, J, C = x.shape
        seq = x_norm.transpose(1, 2)  # [B, J, T, C]
        outs = []
        for window, stgc in zip(self.scales, self.stgc):
            outs.append(stgc(seq.reshape(-1, window, C)).reshape(B, J, T, C))
        outs = torch.stack(outs, dim=-1)  # [B, J, T, C, S]

        if self.window_selector is None:
            out = outs.mean(dim=-1)
        else:
            out = (outs * self.window_selector(x)[:, :, None, None, :]).sum(dim=-1)
        return out.transpose(1, 2)
