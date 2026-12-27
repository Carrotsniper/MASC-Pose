import random

import numpy as np
import torch
import yaml
from easydict import EasyDict


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_config(path, overrides=()):
    """Loads a YAML config and applies overrides of the form ``key=value``."""
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    for override in overrides:
        key, value = override.split('=', 1)
        config[key] = yaml.safe_load(value)
    return EasyDict(config)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, epoch, min_mpjpe, optimizer=None):
    checkpoint = {'model': model.state_dict(), 'epoch': epoch, 'min_mpjpe': float(min_mpjpe)}
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(path, model):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    print(f"[INFO] Loaded {path} (epoch {checkpoint['epoch']}, best MPJPE {checkpoint['min_mpjpe']:.2f} mm)")
    return checkpoint
