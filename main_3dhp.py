"""Trains and evaluates MASC-Pose on MPI-INF-3DHP."""
import os
from collections import defaultdict

import numpy as np
import scipy.io as scio
import torch
from tqdm import tqdm

from data.const import MPI_LEFT_JOINTS, MPI_RIGHT_JOINTS, MPI_ROOT_JOINT, mpi_test_resolution
from data.reader.motion_dataset import MPI3DHPTest, MPI3DHPTrain
from utils.data import flip_data
from utils.engine import build_loader, parse_args, run
from utils.metrics import auc, pck


@torch.no_grad()
def predict(model, x):
    """Predicts normalised root-relative poses [B, 17, 3] of the centre frames with flip augmentation."""
    flipped = flip_data(model(flip_data(x, MPI_LEFT_JOINTS, MPI_RIGHT_JOINTS)), MPI_LEFT_JOINTS, MPI_RIGHT_JOINTS)
    pred = ((model(x) + flipped) / 2)[:, x.shape[1] // 2]
    pred[:, MPI_ROOT_JOINT] = 0
    return pred


def build_evaluator(args, opts):
    loader = build_loader(MPI3DHPTest(args), args.test_batch_size, opts.num_workers)

    def evaluate(model, device):
        model.eval()
        error_sum, pcks, aucs, poses = 0., [], [], defaultdict(list)
        for x, y, sequences in tqdm(loader, desc='Evaluating'):
            x, y = x.to(device), y.to(device)
            width = torch.tensor([mpi_test_resolution(seq)[0] for seq in sequences], device=device)
            pred = predict(model, x) * width[:, None, None] / 2  # mm
            errors = torch.norm(pred - y, dim=-1)

            error_sum += errors.mean().item() * len(x)
            # As in prior work, PCK and AUC are averaged over batches of test_batch_size frames
            pcks.append(pck(errors))
            aucs.append(auc(errors))
            for seq, pose in zip(sequences, pred.cpu().numpy()):
                poses[seq].append(pose)

        metrics = {'mpjpe': error_sum / len(loader.dataset), 'pck': np.mean(pcks), 'auc': np.mean(aucs)}
        print(f"MPJPE: {metrics['mpjpe']:.2f} mm\nPCK:   {metrics['pck']:.2f}\nAUC:   {metrics['auc']:.2f}")
        if opts.eval_only:
            # (3, 17, 1, n_frames) per sequence, the layout of the official MATLAB evaluation
            os.makedirs(opts.output_dir, exist_ok=True)
            path = os.path.join(opts.output_dir, 'inference_data.mat')
            scio.savemat(path, {seq: np.stack(p, axis=-1).transpose(1, 0, 2)[:, :, None] for seq, p in poses.items()})
            print(f'[INFO] Predictions saved to {path}')
        return metrics

    return evaluate


if __name__ == '__main__':
    run(parse_args('configs/mpi_inf_3dhp/mascpose.yaml', 'checkpoint/mpi_inf_3dhp', default_seed=1),
        build_train_set=MPI3DHPTrain,
        build_evaluator=build_evaluator)
