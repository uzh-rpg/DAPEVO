# DAPEVO: Deep Adaptive Patch Frame-Event Visual Odometry

This repository contains the source code for our paper:
📄 DAPEVO: [arXiv:2609.30947](https://arxiv.org/abs/2609.30947)

<p align="center">
  <img src="./assets/figure_DAPEVO.png" width="500">
</p>



DAPEVO is a learned monocular RGB–event visual odometry system built on [DPVO](https://github.com/princeton-vl/DPVO) and [DEVO](https://github.com/tum-vision/DEVO). It fuses RGB and event information adaptively, which gives it two main advantages:

1. **Robustness to degradation of either modality**: when one modality becomes unreliable (e.g., dark or blurred RGB, or few informative events), DAPEVO relies more on the other, adaptively for each patch reprojection.
2. **Tracking beyond the RGB frame rate**: DAPEVO doesn't require RGB images and event voxel grids at the same rate, so it keeps tracking using events in between RGB images when these are sparse or missing. This is especially useful with low-frame-rate RGB cameras.


### Performance

We optimized the underlying DPVO code and CUDA kernels. The repository can run both DAPEVO and DPVO (with the original DPVO checkpoint). Measured frame rate on UZH-FPV davis:

| GPU | DPVO (original) | DPVO (ours) | DAPEVO |
|---|---|---|---|
| RTX 5090 | 55.5 fps | 145 fps | 112 fps |
| Quadro RTX 8000 | 17.9 fps | 42.0 fps | 27.4 fps |
| Jetson Orin NX 16 GB | 2.9 fps | 6.7 fps | 4.7 fps |
| Jetson Orin NX 16 GB, fast config | 6.3 fps | 15.6 fps | 11.4 fps |

The [original DPVO](https://github.com/princeton-vl/DPVO) code is not compiled; compiling the parts that can be compiled doesn't improve much (60.0 fps instead of 55.5 on the RTX 5090).



### Sensor requirements

DAPEVO requires **pixel-aligned RGB and event sensors**: a shared pixel array (e.g., DAVIS) or a calibrated beamsplitter setup.


## Setup

Run all commands in this README from the repository root.

**1. Create the conda environment** (Python, the Eigen headers and ninja):

```bash
conda env create -f environment.yml
conda activate dapevo
```

**2. Install PyTorch** for your CUDA toolkit version (`nvcc --version`). Blackwell GPUs need CUDA 13. Tested combinations:

| CUDA toolkit | tested on | install |
|---|---|---|
| 12.x | Turing | `pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121` |
| 13.x | Blackwell | `pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130` |

**3. Build and install DAPEVO.** If you have several CUDA toolkits, first set `CUDA_HOME` to the one matching PyTorch, e.g. `export CUDA_HOME=/usr/local/cuda-12.4`.

```bash
pip install -e ".[train]" --no-build-isolation
```

`[train]` also installs TensorBoard and W&B, which are only needed for training. If you only want to evaluate, leave it out: `pip install -e . --no-build-isolation`.

### Jetson Orin

On a Jetson Orin with CUDA 13 (tested on an Orin NX, L4T R39.2), replace steps 1–3 with:

```bash
./install_on_jetson.sh
source .venv/bin/activate
```


## Checkpoints

Download `dapevo.pth`, the model evaluated in the paper, from the [releases](https://github.com/uzh-rpg/DAPEVO/releases) into `checkpoints/`:

```bash
mkdir -p checkpoints
wget -P checkpoints https://github.com/uzh-rpg/DAPEVO/releases/latest/download/dapevo.pth
```

The DPVO baseline and stage 1 of training also need DPVO's checkpoint: take `dpvo.pth` out of the `models.zip` linked in the [DPVO README](https://github.com/princeton-vl/DPVO) and put it next to it.

```
checkpoints/
├── dapevo.pth      # loaded by configs/model/dapevo.yaml
└── dpvo.pth        # loaded by configs/model/dpvo.yaml
```

## Usage

`scripts/evaluate.py` runs DAPEVO on one or more sequences. Every key of the model config is also a flag; `--dataset <dataset> --help` lists them all.

See [DATASETS.md](DATASETS.md) for how to set up each dataset and how to run DAPEVO on your own recordings.

### Dataset configs

Each tested dataset has a dataset config, `configs/datasets/<dataset>.yaml`.

To run evaluation on these datasets, you need to say where each dataset is stored on your machine:

```bash
cp configs/datasets/roots.example.yaml configs/datasets/roots.yaml
```

And then edit `configs/datasets/roots.yaml` by writing the path of each dataset you have and deleting the other lines.

### Example: UZH-FPV

1. Download the DAVIS sequences *with ground truth* from [fpv.ifi.uzh.ch](https://fpv.ifi.uzh.ch/).
2. Set `uzh_fpv_davis` in `roots.yaml` to their folder.
3. Undistort the frames and convert the events:
   ```bash
   python scripts/preprocess.py --dataset uzh_fpv_davis
   ```
4. Evaluate all sequences in the dataset:
   ```bash
   python scripts/evaluate.py --dataset uzh_fpv_davis
   ```

   or only one:
   ```bash
   python scripts/evaluate.py --sequence uzh_fpv_davis:indoor_forward_7
   ```

Results are written to `outputs/uzh_fpv_davis/dapevo/<sequence>/`.

Results vary from run to run. Add `--trials 5` to run each sequence 5 times and report the mean and median.

The model is set by `--model_config`, `configs/model/dapevo.yaml` by default. To run the
DPVO baseline (RGB only) instead, pass its model config:

```bash
python scripts/evaluate.py --dataset uzh_fpv_davis --model_config configs/model/dpvo.yaml
```

### Other datasets

HKU, MVSEC, Malapert and the TartanEvent competition set work like UZH-FPV.
[DATASETS.md](DATASETS.md) explains how to download and preprocess each one, and how to
evaluate on the TartanEvent validation split.

### Your own data

`--dataset custom` runs DAPEVO on your own recording, with no preprocessing.
[DATASETS.md](DATASETS.md#your-own-data) explains how to arrange the frames, timestamps,
calibration and events.

### Fewer RGB frames

DAPEVO keeps tracking with events between RGB frames. To simulate a slower RGB camera `--rgb_stride 6` keeps one frame in 6, and `--event_rate_mult 6` builds 6 event voxel grids for every remaining RGB frame, which keeps the events at the original rate:

```bash
python scripts/evaluate.py --dataset uzh_fpv_davis --rgb_stride 6 --event_rate_mult 6
```

Without `--rgb_stride`, `--event_rate_mult N` builds N event voxel grids per RGB frame, which raises the event rate N times. Where the camera dropped frames, `--fill_missing_rgb` fills each gap with event voxel grids, so the event rate stays constant; it needs regularly spaced RGB frames.

## Training

Training runs in two stages on the TartanEvent training set. First download it and
voxelize its events as described in [DATASETS.md](DATASETS.md#tartanevent).

```bash
# stage 1: event encoders and patch scorer; needs checkpoints/dpvo.pth
python scripts/train.py --config configs/train/stage1_event.yaml
# stage 2: fusion gate and context MLP, then the update operator
python scripts/train.py --config configs/train/stage2_fusion.yaml
```

`--override key=value` changes any config key. Weights & Biases logging is off by
default (`--override wandb=true`).


## Citation

```bibtex
@misc{gandolfi2026dapevo,
  title         = {{DAPEVO}: Deep Adaptive Patch Frame-Event Visual Odometry},
  author        = {Luca Gandolfi and Simone Nascivera and Roberto Pellerito and Rong Zou and Chiara Plizzari and Davide Scaramuzza},
  year          = {2026},
  eprint        = {2609.30947},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.30947}
}
```

## License

MIT, see [LICENSE](LICENSE). Parts of the code come from
[DPVO](https://github.com/princeton-vl/DPVO), [DEVO](https://github.com/tum-vision/DEVO),
[lietorch](https://github.com/princeton-vl/lietorch),
[DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) and
[pytorch_scatter](https://github.com/rusty1s/pytorch_scatter); their licenses are
included in the same file.

## Acknowledgements

This work builds on [DPVO](https://github.com/princeton-vl/DPVO) and
[DEVO](https://github.com/tum-vision/DEVO). TartanEvent, its competition subset and the
Malapert sequences were released with [RAMP-VO](https://github.com/uzh-rpg/rampvo).
