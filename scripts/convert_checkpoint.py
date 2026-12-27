"""
Converts checkpoints of the pre-release code (LG3DPose_SkelDiffGNN) to MASC-Pose.

Drops the optimizer state, the fixed adjacency buffers and the scale selectors that the old code
created in blocks that never used them.

    python scripts/convert_checkpoint.py old/best_epoch.pth.tr checkpoint/mascpose_h36m.pth
"""
import argparse
import re

import numpy as np
import torch

BLOCKS = {'att_spatial': 'spatial_attn', 'att_temporal': 'temporal_attn',
          'graph_spatial': 'sagcn', 'graph_temporal': 'amtm'}


def convert_key(key, scales):
    """Returns the new name of a parameter, or None if it is no longer needed."""
    key = re.sub(r'^module\.', '', key)
    key = key.replace('joints_embed.', 'joint_embed.').replace('rep_logit.fc.', 'pre_head.0.')
    key = re.sub(r'^fusion_stage(\d)\.', lambda m: f'progressive_fusion.{int(m[1]) - 1}.', key)

    match = re.match(r'(layers\.\d+\.)(att_spatial|att_temporal|graph_spatial|graph_temporal)\.(.*)', key)
    if not match:
        return re.sub(r'^(layers\.\d+\.)fusion\.', r'\1adaptive_fusion.', key)
    layer, block, rest = match.groups()

    if rest.startswith('window_selector.'):
        if block != 'graph_temporal':
            return None
        rest = rest.replace('window_selector.motion_analyzer.', 'mixer.window_selector.mlp.')
    elif rest.startswith('gcn_'):
        scale, rest = re.match(r'gcn_(\d+)\.(.*)', rest).groups()
        rest = rest.replace('U.', 'theta_self.').replace('V.', 'theta_nei.').replace('batch_norm.', 'norm.')
        rest = f'mixer.stgc.{scales.index(int(scale))}.{rest}'
    elif block == 'graph_spatial' and rest.startswith('mixer.'):
        if re.match(r'mixer\.A_\d+$', rest):
            return None
        rest = rest.replace('step_weights', 'balance_weights').replace('batch_norm.', 'norm.')
        rest = rest.replace('theta.0.', 'theta_self.')
        rest = re.sub(r'theta\.(\d+)\.', lambda m: f'theta_nei.{int(m[1]) - 1}.', rest)
    return f'{layer}{BLOCKS[block]}.{rest}'


def convert_state_dict(state_dict):
    scales = sorted({int(m[1]) for m in (re.search(r'\.gcn_(\d+)\.', k) for k in state_dict) if m})
    converted = {}
    for key, value in state_dict.items():
        new_key = convert_key(key, scales)
        if new_key is not None:
            converted[new_key] = value.clone()
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source')
    parser.add_argument('target')
    opts = parser.parse_args()

    # Old checkpoints store numpy scalars next to the weights
    allowed = [np._core.multiarray.scalar, np.dtype, type(np.dtype('float64'))]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(opts.source, map_location='cpu', weights_only=True)
    torch.save({
        'model': convert_state_dict(checkpoint['model']),
        'epoch': int(checkpoint['epoch']),
        'min_mpjpe': float(checkpoint['min_mpjpe']),
    }, opts.target)
    print(f"Saved {opts.target} (epoch {checkpoint['epoch']}, MPJPE {checkpoint['min_mpjpe']:.2f} mm)")


if __name__ == '__main__':
    main()
