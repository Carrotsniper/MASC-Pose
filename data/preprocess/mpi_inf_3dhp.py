"""
Converts the MPI-INF-3DHP annotations to .npz files. Run from the repository root:

    python -m data.preprocess.mpi_inf_3dhp --source /path/to/mpi_inf_3dhp

The source folder must contain train_data/S*/Seq*/annot.mat and test_data/TS*/annot_data.mat.
Adapted from https://github.com/paTRICK-swk/P-STMO
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import scipy.io as scio

# (number of frames, fps) of each training sequence
SEQUENCE_INFO = {
    ('S1', 'Seq1'): (6416, 25), ('S1', 'Seq2'): (12430, 50),
    ('S2', 'Seq1'): (6502, 25), ('S2', 'Seq2'): (6081, 25),
    ('S3', 'Seq1'): (12488, 50), ('S3', 'Seq2'): (12283, 50),
    ('S4', 'Seq1'): (6171, 25), ('S4', 'Seq2'): (6675, 25),
    ('S5', 'Seq1'): (12820, 50), ('S5', 'Seq2'): (12312, 50),
    ('S6', 'Seq1'): (6188, 25), ('S6', 'Seq2'): (6145, 25),
    ('S7', 'Seq1'): (6239, 25), ('S7', 'Seq2'): (6320, 25),
    ('S8', 'Seq1'): (6468, 25), ('S8', 'Seq2'): (6054, 25),
}
CAMERAS = [0, 1, 2, 4, 5, 6, 7, 8]
JOINTS = [7, 5, 14, 15, 16, 9, 10, 11, 23, 24, 25, 18, 19, 20, 4, 3, 6]


def convert_train(source):
    sequences = {}
    for (subject, seq), (n_frames, fps) in SEQUENCE_INFO.items():
        print(f'Loading {subject} {seq}')
        annot = scio.loadmat(source / 'train_data' / subject / seq / 'annot.mat')
        cameras = {}
        for cam in CAMERAS:
            cameras[str(cam)] = {
                'data_2d': annot['annot2'][cam][0].reshape(-1, 28, 2)[:n_frames, JOINTS],
                'data_3d': annot['univ_annot3'][cam][0].reshape(-1, 28, 3)[:n_frames, JOINTS],
            }
        sequences[f'{subject} {seq}'] = [cameras, fps]
    return sequences


def convert_test(source):
    sequences = {}
    for path in sorted((source / 'test_data').glob('TS*/*.mat')):
        print(f'Loading {path.parent.name}')
        with h5py.File(path) as annot:
            sequences[path.parent.name] = {
                'data_2d': np.squeeze(annot['annot2'][:]),
                'data_3d': np.squeeze(annot['univ_annot3'][:]),
                'valid': np.squeeze(annot['valid_frame'][:]),
            }
    return sequences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', type=Path, default=Path('data/motion3dhp'))
    opts = parser.parse_args()

    opts.target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(opts.target / 'data_train_3dhp', data=convert_train(opts.source))
    np.savez_compressed(opts.target / 'data_test_3dhp', data=convert_test(opts.source))


if __name__ == '__main__':
    main()
