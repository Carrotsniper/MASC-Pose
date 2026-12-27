import pickle

import numpy as np

from data.const import H36M_LEFT_JOINTS, H36M_RIGHT_JOINTS


def read_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def flip_data(data, left_joints=H36M_LEFT_JOINTS, right_joints=H36M_RIGHT_JOINTS):
    """Mirrors poses [..., J, D] (array or tensor) horizontally and swaps left and right joints."""
    flipped = data.clone() if hasattr(data, 'clone') else data.copy()
    flipped[..., 0] *= -1
    flipped[..., left_joints + right_joints, :] = flipped[..., right_joints + left_joints, :]
    return flipped


def normalize_screen_coordinates(x, w, h):
    """Maps pixel coordinates so that [0, w] becomes [-1, 1], preserving the aspect ratio."""
    assert x.shape[-1] == 2
    return x / w * 2 - [1, h / w]


def resample(ori_len, target_len):
    """
    Randomly resamples a sequence of ``ori_len`` frames to ``target_len`` frame indices.
    Adapted from https://github.com/Walter0807/MotionBERT/blob/main/lib/utils/utils_data.py
    """
    even = np.linspace(0, ori_len, num=target_len, endpoint=False)
    if ori_len < target_len:
        low, high = np.floor(even), np.ceil(even)
        sel = np.random.randint(2, size=even.shape)
        result = np.sort(sel * low + (1 - sel) * high)
    else:
        interval = even[1] - even[0]
        result = np.random.random(even.shape) * interval + even
    return np.clip(result, a_min=0, a_max=ori_len - 1).astype(np.uint32)


def split_clips(vid_list, n_frames, data_stride):
    """
    Splits consecutive frames of each video into clips of ``n_frames``. Videos that are shorter
    than a clip are resampled; an incomplete tail of a longer video is dropped.
    Adapted from https://github.com/Walter0807/MotionBERT/blob/main/lib/utils/utils_data.py
    """
    result = []
    st = 0
    i = 0
    saved = set()
    while i < len(vid_list):
        i += 1
        if i - st == n_frames:
            result.append(range(st, i))
            saved.add(vid_list[i - 1])
            st = st + data_stride
        if i == len(vid_list):
            break
        if vid_list[i] != vid_list[i - 1]:
            if vid_list[i - 1] not in saved:
                result.append(resample(i - st, n_frames) + st)
                saved.add(vid_list[i - 1])
            st = i
    return result
