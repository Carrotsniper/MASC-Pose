"""Adapted from https://github.com/Walter0807/MotionBERT/blob/main/lib/data/datareader_h36m.py"""
import os

import numpy as np

from utils.data import read_pkl, split_clips

CAMERA_RESOLUTION = {
    '54138969': (1000, 1002),
    '60457274': (1000, 1002),
    '55011271': (1000, 1000),
    '58860488': (1000, 1000),
}


class DataReaderH36M:
    """Reads the Human3.6M file with 2D detections and 3D labels in image coordinates."""

    def __init__(self, dt_root, dt_file, n_frames, data_stride_train, data_stride_test):
        self.dt_dataset = read_pkl(os.path.join(dt_root, dt_file))
        self.n_frames = n_frames
        self.stride = {'train': data_stride_train, 'test': data_stride_test}
        self._split_id = {}

    def get_split_id(self, split):
        if split not in self._split_id:
            self._split_id[split] = split_clips(self.dt_dataset[split]['source'], self.n_frames, self.stride[split])
        return self._split_id[split]

    def _get_resolution(self, split):
        return np.array([CAMERA_RESOLUTION[name] for name in self.dt_dataset[split]['camera_name']])

    def read_2d(self, split):
        """Returns [N, 17, 3] normalised 2D detections with their confidence."""
        data = self.dt_dataset[split]
        w, h = self._get_resolution(split).T[:, :, None]
        joints = data['joint_2d'][:, :, :2].astype(np.float32)
        joints[..., 0] = joints[..., 0] / w * 2 - 1
        joints[..., 1] = joints[..., 1] / w * 2 - h / w
        confidence = data['confidence'].astype(np.float32).reshape(len(joints), -1, 1)
        return np.concatenate((joints, confidence), axis=2)

    def read_3d(self, split):
        """Returns [N, 17, 3] normalised 3D labels."""
        w, h = self._get_resolution(split).T[:, :, None]
        joints = self.dt_dataset[split]['joint3d_image'][:, :, :3].astype(np.float32)
        joints[..., 0] = joints[..., 0] / w * 2 - 1
        joints[..., 1] = joints[..., 1] / w * 2 - h / w
        joints[..., 2] = joints[..., 2] / w * 2
        return joints

    def get_clips(self, split):
        """Returns 2D inputs and 3D labels, both [n_clips, n_frames, 17, 3]."""
        split_id = np.array(self.get_split_id(split))
        return self.read_2d(split)[split_id], self.read_3d(split)[split_id]

    def denormalize(self, clips):
        """Maps test predictions [n_clips, n_frames, 17, 3] back to image coordinates."""
        first_frames = [clip[0] for clip in self.get_split_id('test')]
        assert len(clips) == len(first_frames), f"Got {len(clips)} clips, expected {len(first_frames)}"
        w, h = self._get_resolution('test')[first_frames].T[:, :, None, None]  # each [n_clips, 1, 1]
        clips = clips.copy()
        clips[..., 0] = (clips[..., 0] + 1) * w / 2
        clips[..., 1] = (clips[..., 1] + h / w) * w / 2
        clips[..., 2] = clips[..., 2] * w / 2
        return clips
