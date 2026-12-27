"""Training loop shared by both datasets."""
import argparse
import os
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from loss.pose3d import compute_loss
from model.mascpose import build_model
from utils.tools import count_parameters, get_config, load_checkpoint, save_checkpoint, set_random_seed


def parse_args(default_config, default_output, default_seed):
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default=default_config, help='path to the config file')
    parser.add_argument('--override', nargs='*', default=[], metavar='KEY=VALUE', help='config values to replace')
    parser.add_argument('--checkpoint', help='weights to evaluate, or to continue from with --resume')
    parser.add_argument('--eval-only', action='store_true', help='evaluate --checkpoint and exit')
    parser.add_argument('--resume', action='store_true', help='continue training from --checkpoint')
    parser.add_argument('--output-dir', default=default_output, help='where checkpoints are saved')
    parser.add_argument('--num-workers', type=int, default=8, help='number of data loading workers')
    parser.add_argument('--seed', type=int, default=default_seed)
    parser.add_argument('--use-wandb', action='store_true', help='log to Weights & Biases')
    parser.add_argument('--wandb-name', help='name of the Weights & Biases run')
    opts = parser.parse_args()
    if (opts.eval_only or opts.resume) and not opts.checkpoint:
        parser.error('--eval-only and --resume need --checkpoint')
    if opts.checkpoint and not (opts.eval_only or opts.resume):
        parser.error('--checkpoint needs --eval-only or --resume')
    return opts


def build_loader(dataset, batch_size, num_workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


def build_optimizer(args, model):
    if args.optimizer == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if args.optimizer == 'adam':
        return torch.optim.Adam(model.parameters(), lr=args.learning_rate, amsgrad=True)
    raise ValueError(f'Unknown optimizer: {args.optimizer}')


def train_one_epoch(args, model, loader, optimizer, device, prepare_target):
    model.train()
    totals, count = defaultdict(float), 0
    for x, y in tqdm(loader, desc='Training'):
        x, y = x.to(device), prepare_target(y.to(device))
        losses = compute_loss(model(x), y, args)

        optimizer.zero_grad()
        losses['total'].backward()
        optimizer.step()

        count += len(x)
        for name, loss in losses.items():
            totals[name] += loss.item() * len(x)
    return {name: total / count for name, total in totals.items()}


def run(opts, build_train_set, build_evaluator, prepare_target=lambda y: y):
    """
    :param build_train_set: args -> training dataset
    :param build_evaluator: (args, opts) -> function that evaluates a model and returns a dict of
                            metrics including 'mpjpe', on which the best checkpoint is selected
    :param prepare_target: Applied to the labels of each training batch
    """
    set_random_seed(opts.seed)
    args = get_config(opts.config, opts.override)
    for key, value in args.items():
        print(f'[INFO]   {key}: {value}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(args).to(device)
    print(f'[INFO] Number of parameters: {count_parameters(model):,}')
    evaluate = build_evaluator(args, opts)

    if opts.eval_only:
        load_checkpoint(opts.checkpoint, model)
        evaluate(model, device)
        return

    train_loader = build_loader(build_train_set(args), args.batch_size, opts.num_workers, shuffle=True)
    optimizer = build_optimizer(args, model)
    start_epoch, min_mpjpe = 0, float('inf')
    if opts.resume:
        checkpoint = load_checkpoint(opts.checkpoint, model)
        if 'optimizer' not in checkpoint:
            raise ValueError('Resume from latest_epoch.pth: this checkpoint has no optimizer state')
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch, min_mpjpe = checkpoint['epoch'], checkpoint['min_mpjpe']

    if opts.use_wandb:
        import wandb
        wandb.init(project='MASC-Pose', name=opts.wandb_name, config=dict(args))

    os.makedirs(opts.output_dir, exist_ok=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        print(f'[INFO] Epoch {epoch}/{args.epochs}')
        lr = optimizer.param_groups[0]['lr']
        losses = train_one_epoch(args, model, train_loader, optimizer, device, prepare_target)
        metrics = evaluate(model, device)
        for group in optimizer.param_groups:
            group['lr'] *= args.lr_decay

        if metrics['mpjpe'] < min_mpjpe:
            min_mpjpe = metrics['mpjpe']
            save_checkpoint(os.path.join(opts.output_dir, 'best_epoch.pth'), model, epoch, min_mpjpe)
        save_checkpoint(os.path.join(opts.output_dir, 'latest_epoch.pth'), model, epoch, min_mpjpe, optimizer)
        if opts.use_wandb:
            wandb.log({'lr': lr, 'eval/min_mpjpe': min_mpjpe, **{f'train/{k}': v for k, v in losses.items()},
                       **{f'eval/{k}': v for k, v in metrics.items()}}, step=epoch)
