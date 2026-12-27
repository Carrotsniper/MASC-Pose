"""
Computes the parameters and MACs of a config. Run from the repository root:

    python -m scripts.compute_macs --config configs/h36m/mascpose.yaml
"""
import argparse

import torch
from thop import profile

from model.mascpose import build_model
from utils.tools import count_parameters, get_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/h36m/mascpose.yaml')
    args = get_config(parser.parse_args().config)

    model = build_model(args).eval()
    n_params = count_parameters(model)
    macs, _ = profile(model, inputs=(torch.randn(1, args.n_frames, args.num_joints, args.dim_in),), verbose=False)
    print(f'Parameters: {n_params / 1e6:.2f} M')
    print(f'MACs:       {macs / 1e9:.2f} G')
    print(f'MACs/frame: {macs / args.n_frames / 1e6:.0f} M')


if __name__ == '__main__':
    main()
