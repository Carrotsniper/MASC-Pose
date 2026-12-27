"""Training losses. All poses are [B, T, J, 3]."""
import torch

# Per-joint weights of the temporal consistency loss; limb ends move most and count most
JOINT_WEIGHTS = [1, 1, 2.5, 2.5, 1, 2.5, 2.5, 1, 1, 1, 1.5, 1.5, 4, 4, 1.5, 4, 4]


def loss_mpjpe(predicted, target):
    assert predicted.shape == target.shape
    return torch.mean(torch.norm(predicted - target, dim=-1))


def loss_n_mpjpe(predicted, target):
    """
    MPJPE after aligning the scale of each frame. Adapted from
    https://github.com/hrhodin/UnsupervisedGeometryAwareRepresentationLearning/blob/master/losses/poses.py
    """
    norm_predicted = torch.mean(torch.sum(predicted ** 2, dim=3, keepdim=True), dim=2, keepdim=True)
    norm_target = torch.mean(torch.sum(target * predicted, dim=3, keepdim=True), dim=2, keepdim=True)
    return loss_mpjpe(norm_target / norm_predicted * predicted, target)


def loss_velocity(predicted, target):
    return loss_mpjpe(predicted[:, 1:] - predicted[:, :-1], target[:, 1:] - target[:, :-1])


def loss_temporal_consistency(predicted):
    """Penalises the joint-weighted squared displacement between consecutive frames."""
    weights = torch.tensor(JOINT_WEIGHTS, device=predicted.device)[:, None]
    return torch.mean(weights * torch.square(predicted[:, 1:] - predicted[:, :-1]))


def compute_loss(predicted, target, args):
    """L = L_m + lambda_s * L_s + lambda_v * L_v + lambda_d * L_d (Eq. 11)"""
    losses = {
        'l_m': loss_mpjpe(predicted, target),
        'l_s': loss_n_mpjpe(predicted, target),
        'l_v': loss_velocity(predicted, target),
        'l_d': loss_temporal_consistency(predicted),
    }
    losses['total'] = losses['l_m'] + args.lambda_s * losses['l_s'] + \
        args.lambda_v * losses['l_v'] + args.lambda_d * losses['l_d']
    return losses
