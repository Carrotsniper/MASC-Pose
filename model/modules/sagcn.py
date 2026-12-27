"""Skeleton-constrained Adaptive GCN (SAGCN), the spatial graph module of MASC-Pose."""
import torch
import torch.nn.functional as F
from torch import nn

# Human3.6M skeleton (17 joints)
H36M_SKELETON = {
    0: [1, 7], 1: [2, 0], 2: [3, 1], 3: [2], 4: [5, 0], 5: [6, 4], 6: [5],
    7: [0, 8], 8: [7, 9], 9: [8, 10], 10: [9],
    11: [12, 8], 12: [13, 11], 13: [12], 14: [15, 8], 15: [16, 14], 16: [15],
}


class SAGCN(nn.Module):
    """
    Splits the update of each joint into a self transformation (hop 0) and a transformation
    of its skeleton neighbours (hops 1..K), balanced by learnable softmax-normalised weights:

        H = ReLU(X + BN(w_self * Theta_self(X) + w_nei * Theta_nei(A_spa X)))

    The paper uses a hop number of K = 1. For the ablation with K > 1, every hop k has its own
    w_nei and Theta_nei and aggregates over A_spa^k.
    """

    def __init__(self, dim, num_joints=17, num_hops=1, skeleton=None):
        super().__init__()
        self.num_hops = num_hops
        self.theta_self = nn.Linear(dim, dim)
        self.theta_nei = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_hops)])
        self.balance_weights = nn.Parameter(torch.ones(num_hops + 1) / (num_hops + 1))
        self.norm = nn.BatchNorm1d(num_joints)
        self.act = nn.ReLU()

        # a_spa[k - 1] is the normalised skeleton adjacency of hop k. It is fixed, so it is rebuilt
        # from the skeleton instead of being stored in checkpoints.
        self.register_buffer('a_spa', self._build_adj(num_joints, num_hops, skeleton or H36M_SKELETON),
                             persistent=False)

        for linear in (self.theta_self, *self.theta_nei):
            nn.init.kaiming_normal_(linear.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(linear.bias)

    @staticmethod
    def _build_adj(num_joints, num_hops, skeleton):
        adj = torch.eye(num_joints)
        for i, neighbours in skeleton.items():
            for j in neighbours:
                adj[i, j] = adj[j, i] = 1
        d_inv_sqrt = torch.diag(adj.sum(dim=1) ** -0.5)
        adj = d_inv_sqrt @ adj @ d_inv_sqrt

        hops = [adj]
        power = adj
        for _ in range(2, num_hops + 1):
            power = power @ adj
            hops.append(power / power.sum(dim=1, keepdim=True))
        return torch.stack(hops)

    def forward(self, x):
        """x: [B, T, J, C]"""
        B, T, J, C = x.shape
        x = x.reshape(B * T, J, C)
        w_self, *w_nei = F.softmax(self.balance_weights, dim=0)
        out = w_self * self.theta_self(x)
        for w, theta, adj in zip(w_nei, self.theta_nei, self.a_spa):
            out = out + w * theta(adj @ x)
        out = self.act(x + self.norm(out))
        return out.reshape(B, T, J, C)
