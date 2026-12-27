"""Evaluation metrics."""
import numpy as np
import torch


def jpe(predicted, target):
    """Per-joint position error of [T, J, 3] poses."""
    assert predicted.shape == target.shape
    return np.linalg.norm(predicted - target, axis=-1)


def acc_error(predicted, target):
    """Acceleration error of [T, J, 3] poses, averaged over the joints."""
    accel_target = target[:-2] - 2 * target[1:-1] + target[2:]
    accel_predicted = predicted[:-2] - 2 * predicted[1:-1] + predicted[2:]
    return np.mean(np.linalg.norm(accel_predicted - accel_target, axis=2), axis=1)


def p_mpjpe(predicted, target):
    """
    MPJPE after rigid alignment (scale, rotation and translation) of [T, J, 3] poses, often
    referred to as "Protocol #2".
    """
    assert predicted.shape == target.shape
    mu_x = np.mean(target, axis=1, keepdims=True)
    mu_y = np.mean(predicted, axis=1, keepdims=True)
    x0 = target - mu_x
    y0 = predicted - mu_y
    norm_x = np.sqrt(np.sum(x0 ** 2, axis=(1, 2), keepdims=True))
    norm_y = np.sqrt(np.sum(y0 ** 2, axis=(1, 2), keepdims=True))
    x0 /= norm_x
    y0 /= norm_y

    U, s, Vt = np.linalg.svd(np.matmul(x0.transpose(0, 2, 1), y0))
    V = Vt.transpose(0, 2, 1)
    R = np.matmul(V, U.transpose(0, 2, 1))
    # Avoid improper rotations (reflections), i.e. rotations with det(R) = -1
    sign_det = np.sign(np.expand_dims(np.linalg.det(R), axis=1))
    V[:, :, -1] *= sign_det
    s[:, -1] *= sign_det.flatten()
    R = np.matmul(V, U.transpose(0, 2, 1))

    scale = np.sum(s, axis=1)[:, None, None] * norm_x / norm_y
    translation = mu_x - scale * np.matmul(mu_y, R)
    return np.mean(jpe(scale * np.matmul(predicted, R) + translation, target), axis=1)


def pck(errors, threshold=150):
    """Percentage of joint errors (in mm) below the threshold."""
    return (errors < threshold).float().mean(dtype=torch.float64).item() * 100


def auc(errors):
    """Mean PCK over thresholds from 0 to 150 mm in steps of 5 mm."""
    return np.mean([pck(errors, threshold) for threshold in np.linspace(0, 150, 31)])
