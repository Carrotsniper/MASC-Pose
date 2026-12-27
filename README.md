# MASC-Pose

Official PyTorch implementation of **Motion-Adaptive Multi-Scale Temporal Modelling with Skeleton-Constrained Spatial Graphs for Efficient 3D Human Pose Estimation** (IJCNN 2026).

Ruochen Li, Shuang Chen, Wenke E, Farshad Arvin, Amir Atapour-Abarghouei

[[Paper]](https://arxiv.org/abs/2604.03652)

MASC-Pose lifts a sequence of 2D poses to 3D. Each encoder layer runs a spatial-temporal attention branch in parallel with a graph branch made of two modules:

- **SAGCN** (`model/modules/sagcn.py`), the Skeleton-constrained Adaptive GCN, models each frame along the skeleton and learns how much a joint relies on itself and on its neighbours.
- **AMTM** (`model/modules/amtm.py`), Adaptive Multi-scale Temporal Modelling, builds similarity-based temporal graphs in short, medium and long windows and fuses them with weights predicted for each joint.

## Results

Results reported in the paper:

| Dataset | Frames | Params | MACs | MACs/frame | MPJPE | P-MPJPE | PCK | AUC |
|---|---|---|---|---|---|---|---|---|
| Human3.6M | 243 | 13.0M | 53.4G | 219M | 37.8 mm | 31.8 mm | – | – |
| MPI-INF-3DHP | 81 | – | – | – | 15.5 mm | – | 99.1 | 88.2 |

## Installation

The code was developed with Python 3.10 and PyTorch 2.8.

```bash
conda create -n mascpose python=3.10
conda activate mascpose
pip install -r requirements.txt
```

## Data

### Human3.6M

1. Get `h36m_sh_conf_cam_source_final.pkl`, the Human3.6M file with Stacked Hourglass 2D detections, by following the instructions of [MotionBERT](https://github.com/Walter0807/MotionBERT), and place it in `data/motion3d/`.
2. Split it into clips:

```bash
python -m data.preprocess.h36m --n-frames 243
```

### MPI-INF-3DHP

Either place the preprocessed `data_train_3dhp.npz` and `data_test_3dhp.npz` of [P-STMO](https://github.com/paTRICK-swk/P-STMO) in `data/motion3dhp/`, or create them from the original annotations:

```bash
python -m data.preprocess.mpi_inf_3dhp --source /path/to/mpi_inf_3dhp
```

The result should look like this:

```
data/
├── motion3d/
│   ├── h36m_sh_conf_cam_source_final.pkl
│   └── H36M-243/
│       ├── train/
│       └── test/
└── motion3dhp/
    ├── data_train_3dhp.npz
    └── data_test_3dhp.npz
```

## Human3.6M

### Evaluation

Download `mascpose_h36m.pth` from the [Releases](https://github.com/Carrotsniper/MASC-Pose/releases) page, place it in `checkpoint/`, then run:

```bash
python main_h36m.py --eval-only --checkpoint checkpoint/mascpose_h36m.pth
```

This prints the overall error and the error per action and per joint. The released weights reach an MPJPE of 37.9 mm and a P-MPJPE of 31.9 mm.

### Training

```bash
python main_h36m.py
```

## MPI-INF-3DHP

We provide the training and evaluation code for MPI-INF-3DHP. Pretrained weights are not included.

### Training

```bash
python main_3dhp.py
```

The settings are in `configs/mpi_inf_3dhp/mascpose.yaml`: 81 frames, temporal scales of 3, 9 and 27 frames, and ground-truth 2D poses as input. The model is evaluated on the test set after every epoch.

### Evaluation

```bash
python main_3dhp.py --eval-only --checkpoint checkpoint/mpi_inf_3dhp/best_epoch.pth
```

This prints MPJPE, PCK and AUC, and saves the predictions to `checkpoint/mpi_inf_3dhp/inference_data.mat`.

## Training options

- `best_epoch.pth` and `latest_epoch.pth` are saved in `checkpoint/h36m/` or `checkpoint/mpi_inf_3dhp/`. Use `--output-dir` to give each run its own folder, otherwise a new run overwrites the previous one.
- To continue an interrupted run, add `--resume --checkpoint checkpoint/h36m/latest_epoch.pth`.
- Add `--use-wandb` to log to Weights & Biases.

### Ablations

Any config value can be replaced on the command line:

```bash
python main_h36m.py --output-dir checkpoint/hops2 --override num_hops=2
python main_h36m.py --output-dir checkpoint/scales_3_9_27 --override temporal_scales=[3,9,27]
python main_h36m.py --output-dir checkpoint/uniform_scales --override adaptive_scales=False
python main_h36m.py --output-dir checkpoint/no_sagcn --override use_sagcn=False
```

### Parameters and MACs

```bash
python -m scripts.compute_macs --config configs/h36m/mascpose.yaml
```

## Citation

```bibtex
@inproceedings{li2026mascpose,
  title={Motion-Adaptive Multi-Scale Temporal Modelling with Skeleton-Constrained Spatial Graphs for Efficient 3D Human Pose Estimation},
  author={Li, Ruochen and Chen, Shuang and E, Wenke and Arvin, Farshad and Atapour-Abarghouei, Amir},
  booktitle={International Joint Conference on Neural Networks (IJCNN)},
  year={2026}
}
```

## Acknowledgements

This code builds on [MotionBERT](https://github.com/Walter0807/MotionBERT), [MotionAGFormer](https://github.com/TaatiTeam/MotionAGFormer), [TCPFormer](https://github.com/AsukaCamellia/TCPFormer) and [P-STMO](https://github.com/paTRICK-swk/P-STMO). We thank the authors for releasing their work.

## License

This project is released under the terms of the [LICENSE](LICENSE) file.
