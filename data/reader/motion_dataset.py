import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from data.const import MPI_LEFT_JOINTS, MPI_RIGHT_JOINTS, MPI_ROOT_JOINT, mpi_test_resolution
from utils.data import flip_data, normalize_screen_coordinates, read_pkl


class MotionDatasetH36M(Dataset):
    """Human3.6M clips written by data/preprocess/h36m.py."""

    def __init__(self, args, split):
        self.train = split == 'train'
        self.flip = args.flip
        folder = os.path.join(args.data_root, args.subset, split)
        self.files = [os.path.join(folder, name) for name in sorted(os.listdir(folder))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        clip = read_pkl(self.files[index])
        pose_2d, pose_3d = clip['data_input'], clip['data_label']
        if self.train and self.flip and random.random() > 0.5:
            pose_2d, pose_3d = flip_data(pose_2d), flip_data(pose_3d)
        return torch.FloatTensor(pose_2d), torch.FloatTensor(pose_3d)


def load_3dhp(path):
    return np.load(path, allow_pickle=True)['data'].item()


def prepare_3dhp_input(pose_2d, w, h):
    """Normalises 2D ground truth and appends a confidence of 1."""
    pose_2d = normalize_screen_coordinates(pose_2d[..., :2], w, h)
    return np.concatenate((pose_2d, np.ones((*pose_2d.shape[:2], 1))), axis=-1)


class MPI3DHPTrain(Dataset):
    """MPI-INF-3DHP training clips of ``n_frames`` frames, taken every ``stride`` frames."""

    def __init__(self, args):
        self.flip = args.flip
        size = 2048
        poses_2d, poses_3d = [], []
        for cameras, _ in load_3dhp(os.path.join(args.data_root, 'data_train_3dhp.npz')).values():
            for anim in cameras.values():
                pose_2d = prepare_3dhp_input(anim['data_2d'], size, size)
                pose_3d = anim['data_3d'] - anim['data_3d'][:, MPI_ROOT_JOINT:MPI_ROOT_JOINT + 1]
                pose_3d = pose_3d / size * 2
                poses_2d.append(self.split(pose_2d, args.n_frames, args.stride))
                poses_3d.append(self.split(pose_3d, args.n_frames, args.stride))
        self.poses_2d = np.concatenate(poses_2d).astype(np.float32)
        self.poses_3d = np.concatenate(poses_3d).astype(np.float32)

    @staticmethod
    def split(data, n_frames, stride):
        """Splits [N, 17, 3] into [n_clips, n_frames, 17, 3]. Short clips at the end are stretched."""
        clips = []
        for start in range(0, len(data), stride):
            clip = data[start:start + n_frames]
            if len(clip) < n_frames:
                clip = clip[np.linspace(0, len(clip), num=n_frames, endpoint=False).astype(int)]
            clips.append(clip)
        return np.stack(clips)

    def __len__(self):
        return len(self.poses_2d)

    def __getitem__(self, index):
        pose_2d, pose_3d = self.poses_2d[index], self.poses_3d[index]
        if self.flip and random.random() > 0.5:
            pose_2d = flip_data(pose_2d, MPI_LEFT_JOINTS, MPI_RIGHT_JOINTS)
            pose_3d = flip_data(pose_3d, MPI_LEFT_JOINTS, MPI_RIGHT_JOINTS)
        return torch.FloatTensor(pose_2d), torch.FloatTensor(pose_3d)


class MPI3DHPTest(Dataset):
    """One sample per valid test frame: the clip centred on it and the root-relative label in mm."""

    def __init__(self, args):
        self.pad = (args.n_frames - 1) // 2
        self.poses_2d, self.poses_3d, self.samples = {}, {}, []
        for seq, anim in load_3dhp(os.path.join(args.data_root, 'data_test_3dhp.npz')).items():
            self.poses_2d[seq] = prepare_3dhp_input(anim['data_2d'], *mpi_test_resolution(seq))
            self.poses_3d[seq] = anim['data_3d'] - anim['data_3d'][:, MPI_ROOT_JOINT:MPI_ROOT_JOINT + 1]
            self.samples += [(seq, frame) for frame in np.flatnonzero(anim['valid'])]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        seq, frame = self.samples[index]
        # Repeat the first and last frame where the clip exceeds the sequence
        frames = np.arange(frame - self.pad, frame + self.pad + 1).clip(0, len(self.poses_2d[seq]) - 1)
        return torch.FloatTensor(self.poses_2d[seq][frames]), torch.FloatTensor(self.poses_3d[seq][frame]), seq
