"""
MASC-Pose: Motion-Adaptive Multi-Scale Temporal Modelling with Skeleton-Constrained Spatial Graphs
for Efficient 3D Human Pose Estimation (IJCNN 2026).
"""
import torch
from torch import nn

from model.modules.amtm import AMTM
from model.modules.attention import Attention
from model.modules.mlp import MLP
from model.modules.sagcn import SAGCN


class Block(nn.Module):
    """Pre-norm residual block: a token mixer (attention, SAGCN or AMTM) followed by an MLP."""

    def __init__(self, dim, mixer, mlp_ratio=4, drop=0., layer_scale_init=1e-5):
        super().__init__()
        self.mixer = mixer
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop=drop)
        self.layer_scale_1 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x):
        x_norm = self.norm1(x)
        mixed = self.mixer(x, x_norm) if isinstance(self.mixer, AMTM) else self.mixer(x_norm)
        x = x + self.layer_scale_1 * mixed
        return x + self.layer_scale_2 * self.mlp(self.norm2(x))


class MASCEncoderLayer(nn.Module):
    """
    Attention branch (spatial -> temporal attention) in parallel with the graph branch
    (SAGCN -> AMTM), merged by softmax-based adaptive fusion.
    """

    def __init__(self, dim, num_heads=8, mlp_ratio=4, drop=0., attn_drop=0., layer_scale_init=1e-5,
                 num_joints=17, num_hops=1, temporal_scales=(9, 27, 81), top_k=2,
                 use_sagcn=True, adaptive_scales=True):
        super().__init__()

        def block(mixer):
            return Block(dim, mixer, mlp_ratio, drop, layer_scale_init)

        def attention(mode):
            return Attention(dim, dim, num_heads, attn_drop=attn_drop, proj_drop=drop, mode=mode)

        self.spatial_attn = block(attention('spatial'))
        self.temporal_attn = block(attention('temporal'))
        self.sagcn = block(SAGCN(dim, num_joints, num_hops) if use_sagcn else nn.Identity())
        self.amtm = block(AMTM(dim, temporal_scales, top_k, adaptive_scales))

        self.adaptive_fusion = nn.Linear(dim * 2, 2)
        nn.init.zeros_(self.adaptive_fusion.weight)
        nn.init.constant_(self.adaptive_fusion.bias, 0.5)

    def forward(self, x):
        x_attn = self.temporal_attn(self.spatial_attn(x))
        x_graph = self.amtm(self.sagcn(x))
        alpha = self.adaptive_fusion(torch.cat((x_attn, x_graph), dim=-1)).softmax(dim=-1)
        return x_attn * alpha[..., 0:1] + x_graph * alpha[..., 1:2]


class MASCPose(nn.Module):
    """
    Lifts a 2D pose sequence [B, T, J, 3] (x, y, confidence) to 3D poses [B, T, J, 3].

    :param n_layers: Number of encoder layers
    :param n_frames: Sequence length T
    :param temporal_scales: Window sizes of AMTM. Each must divide ``n_frames``
    :param top_k: Neighbours k kept per frame in the temporal graphs of AMTM
    :param num_hops: Hop number K of SAGCN
    :param use_sagcn: Ablation switch, False removes the spatial graph convolution
    :param adaptive_scales: Ablation switch, False averages the temporal scales uniformly
    """
    FUSION_INTERVAL = 4  # features are aggregated across layers after every 4th layer
    FUSION_SCALE = 0.1

    def __init__(self, n_layers=16, dim_in=3, dim_feat=128, dim_rep=512, dim_out=3, num_heads=8, mlp_ratio=4,
                 drop=0., attn_drop=0., layer_scale_init=1e-5, num_joints=17, n_frames=243,
                 temporal_scales=(9, 27, 81), top_k=2, num_hops=1, use_sagcn=True, adaptive_scales=True):
        super().__init__()
        for scale in temporal_scales:
            if n_frames % scale != 0:
                raise ValueError(f"Temporal scale {scale} does not divide n_frames={n_frames}")

        self.joint_embed = nn.Linear(dim_in, dim_feat)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        self.layers = nn.ModuleList([
            MASCEncoderLayer(dim_feat, num_heads, mlp_ratio, drop, attn_drop, layer_scale_init, num_joints,
                             num_hops, temporal_scales, top_k, use_sagcn, adaptive_scales)
            for _ in range(n_layers)
        ])

        # Progressive layer fusion: stage s sees the features of all stages up to s
        self.progressive_fusion = nn.ModuleList([
            nn.Linear(dim_feat * (stage + 1), dim_feat) for stage in range(n_layers // self.FUSION_INTERVAL)
        ])
        for linear in self.progressive_fusion:
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

        self.norm = nn.LayerNorm(dim_feat)
        self.pre_head = nn.Sequential(nn.Linear(dim_feat, dim_rep), nn.Tanh())
        self.head = nn.Linear(dim_rep, dim_out)

    def forward(self, x):
        x = self.joint_embed(x) + self.pos_embed

        stage_features = []
        for i, layer in enumerate(self.layers, start=1):
            x = layer(x)
            if i % self.FUSION_INTERVAL == 0:
                stage_features.append(x)
                fused = self.progressive_fusion[len(stage_features) - 1](torch.cat(stage_features, dim=-1))
                x = x + self.FUSION_SCALE * fused

        return self.head(self.pre_head(self.norm(x)))


def build_model(args):
    """Builds MASC-Pose from a config."""
    return MASCPose(
        n_layers=args.n_layers, dim_in=args.dim_in, dim_feat=args.dim_feat, dim_rep=args.dim_rep,
        dim_out=args.dim_out, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio, drop=args.drop,
        attn_drop=args.attn_drop, layer_scale_init=args.layer_scale_init, num_joints=args.num_joints,
        n_frames=args.n_frames, temporal_scales=args.temporal_scales, top_k=args.top_k,
        num_hops=args.num_hops, use_sagcn=args.get('use_sagcn', True),
        adaptive_scales=args.get('adaptive_scales', True),
    )
