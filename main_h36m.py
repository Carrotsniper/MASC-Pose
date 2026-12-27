"""Trains and evaluates MASC-Pose on Human3.6M."""
import numpy as np
import torch
from tqdm import tqdm

from data.const import H36M_JOINT_NAMES
from data.reader.h36m import DataReaderH36M
from data.reader.motion_dataset import MotionDatasetH36M
from utils.data import flip_data
from utils.engine import build_loader, parse_args, run
from utils.metrics import acc_error, jpe, p_mpjpe

# Test videos with corrupted ground truth, excluded by convention
BLOCK_LIST = ['s_09_act_05_subact_02', 's_09_act_10_subact_02', 's_09_act_13_subact_01']


@torch.no_grad()
def predict(model, loader, device, flip):
    model.eval()
    predictions = []
    for x, _ in tqdm(loader, desc='Evaluating'):
        x = x.to(device)
        pred = model(x)
        if flip:
            pred = (pred + flip_data(model(flip_data(x)))) / 2
        pred[:, :, 0] = 0  # root-relative
        predictions.append(pred.cpu().numpy())
    return np.concatenate(predictions)


def compute_metrics(predictions, reader):
    """Computes the errors of normalised predictions [n_clips, n_frames, 17, 3], averaged over the actions."""
    data = reader.dt_dataset['test']
    actions, sources = np.array(data['action']), np.array(data['source'])
    factors, gts = np.array(data['2.5d_factor']), np.array(data['joints_2.5d_image'])
    n_frames = len(actions)

    # Frames that occur in several clips are averaged over the clips
    joint_error, p2_error = np.zeros((n_frames, gts.shape[1])), np.zeros(n_frames)
    accel_error, count = np.zeros(n_frames), np.zeros(n_frames)
    for pred, frames in zip(reader.denormalize(predictions), reader.get_split_id('test')):
        frames = np.asarray(frames)
        if sources[frames[0]][:-6] in BLOCK_LIST:
            continue
        pred = pred * factors[frames][:, None, None]
        pred = pred - pred[:, :1]
        gt = gts[frames] - gts[frames][:, :1]
        joint_error[frames] += jpe(pred, gt)
        p2_error[frames] += p_mpjpe(pred, gt)
        accel_error[frames[:-2]] += acc_error(pred, gt)
        count[frames] += 1

    names = sorted(set(actions))
    masks = [(actions == name) & (count > 0) for name in names]
    per_action = {name: (np.mean(joint_error[mask] / count[mask][:, None]), np.mean(p2_error[mask] / count[mask]))
                  for name, mask in zip(names, masks)}
    per_joint = np.mean([np.mean(joint_error[mask] / count[mask][:, None], axis=0) for mask in masks], axis=0)
    mpjpe, p2 = np.mean(list(per_action.values()), axis=0)
    accel = np.mean([np.mean(accel_error[mask] / count[mask]) for mask in masks])
    return {'mpjpe': mpjpe, 'p_mpjpe': p2, 'acceleration_error': accel}, per_action, per_joint


def build_evaluator(args, opts):
    loader = build_loader(MotionDatasetH36M(args, 'test'), args.batch_size, opts.num_workers)
    reader = DataReaderH36M(args.data_root, args.dt_file, args.n_frames,
                            data_stride_train=args.n_frames // 3, data_stride_test=args.n_frames)

    def evaluate(model, device):
        metrics, per_action, per_joint = compute_metrics(predict(model, loader, device, args.flip), reader)
        if opts.eval_only:
            print(f"\n{'Action':<16}{'MPJPE':>8}{'P-MPJPE':>10}")
            for name, (p1, p2) in per_action.items():
                print(f'{name:<16}{p1:>8.2f}{p2:>10.2f}')
            print(f"\n{'Joint':<16}{'MPJPE':>8}")
            for name, error in zip(H36M_JOINT_NAMES, per_joint):
                print(f'{name:<16}{error:>8.2f}')
        print(f"\nProtocol #1 (MPJPE):   {metrics['mpjpe']:.2f} mm")
        print(f"Protocol #2 (P-MPJPE): {metrics['p_mpjpe']:.2f} mm")
        print(f"Acceleration error:    {metrics['acceleration_error']:.2f} mm/s^2")
        return metrics

    return evaluate


if __name__ == '__main__':
    run(parse_args('configs/h36m/mascpose.yaml', 'checkpoint/h36m', default_seed=0),
        build_train_set=lambda args: MotionDatasetH36M(args, 'train'),
        build_evaluator=build_evaluator,
        prepare_target=lambda y: y - y[..., :1, :])
