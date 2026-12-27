"""
Splits Human3.6M into clips. Run from the repository root:

    python -m data.preprocess.h36m --n-frames 243

Adapted from https://github.com/Walter0807/MotionBERT/blob/main/tools/convert_h36m.py
"""
import argparse
import os
import pickle

import numpy as np
from tqdm import tqdm

from data.reader.h36m import DataReaderH36M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-frames', type=int, default=243)
    parser.add_argument('--data-root', default='data/motion3d')
    parser.add_argument('--dt-file', default='h36m_sh_conf_cam_source_final.pkl')
    opts = parser.parse_args()

    np.random.seed(0)
    reader = DataReaderH36M(opts.data_root, opts.dt_file, opts.n_frames,
                            data_stride_train=opts.n_frames // 3, data_stride_test=opts.n_frames)
    for split in ('train', 'test'):
        folder = os.path.join(opts.data_root, f'H36M-{opts.n_frames}', split)
        os.makedirs(folder, exist_ok=True)
        inputs, labels = reader.get_clips(split)
        for i, (data_input, data_label) in enumerate(zip(tqdm(inputs, desc=split), labels)):
            with open(os.path.join(folder, f'{i:08d}.pkl'), 'wb') as f:
                pickle.dump({'data_input': data_input, 'data_label': data_label}, f)


if __name__ == '__main__':
    main()
