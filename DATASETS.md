# Datasets

This page explains how to prepare the public datasets we evaluated on in the paper, and
how to run DAPEVO on your own recordings.

- [Public datasets](#public-datasets): [TartanEvent](#tartanevent),
  [TartanEvent competition](#tartanevent-competition), [UZH-FPV](#uzh-fpv), [HKU](#hku),
  [MVSEC](#mvsec), [Malapert](#malapert)
- [Your own data](#your-own-data)

## Public datasets

Every public dataset is set up in the same way, and the sections below give the details
for each one.

**1. Download** the dataset as its section describes.

**2. Tell DAPEVO where it is.** Copy the template once, then write the path of each
dataset you have and delete the lines of the others:

```bash
cp configs/datasets/roots.example.yaml configs/datasets/roots.yaml
```

**3. Preprocess it**, which prepares every sequence of the dataset:

```bash
python scripts/preprocess.py --dataset <name>
```

**4. Evaluate** with `python scripts/evaluate.py --dataset <name>`, as in the
[UZH-FPV example](README.md#example-uzh-fpv) of the README.

### TartanEvent

TartanEvent adds events to the [TartanAir](https://theairlab.org/tartanair-dataset/)
sequences, and we use it for training and validation. The events are released with
[RAMP-VO](https://github.com/uzh-rpg/rampvo), whose `scripts/download_tartanevent.sh`
unpacks them next to the TartanAir images:

```
<tartan>/<scene>/<Easy|Hard>/<P00N>/
    image_left/  depth_left/  pose_left.txt  timestamps.txt  events.h5
```

Training and validation read voxel grids built from the events in advance. The command
below writes them into each sequence's folder, so set both `tartan` and `tartan_prevox`
in `roots.yaml` to the TartanEvent folder:

```bash
python scripts/preprocess.py --dataset tartan
```

The validation split has its own evaluation script, which writes ATE and AUC to
`outputs/tartan/`:

```bash
python scripts/evaluate_tartanevent.py
```

To test robustness, `--scenario` degrades one of the two sensors on every sequence, for
example `--scenario dark_rgb`; `--help` lists all the scenarios.

### TartanEvent competition

This is the mono track of the ECCV 2020 TartanAir SLAM competition with simulated events,
available as
[TartanEvent_competition.zip](https://download.ifi.uzh.ch/rpg/web/data/iros24_rampvo/datasets/TartanEvent_competition.zip):

```
<tartan_competition>/mono/<ME000..ME007|MH000..MH007>/
    image_left/  timestamps.txt  pose_left.txt  events.h5
```

Its events are compressed, which makes evaluation slow. Preprocessing offers two faster
alternatives; pick one with `--stage`:

```bash
# voxel grids built in advance (about 110 GB for the 16 sequences)
python scripts/preprocess.py --dataset tartan_competition --stage voxelize
# or an uncompressed copy of the events (about 640 GB for the 16 sequences)
python scripts/preprocess.py --dataset tartan_competition --stage decompress_events
```

### UZH-FPV

Download the DAVIS sequences *with ground truth* from
[fpv.ifi.uzh.ch](https://fpv.ifi.uzh.ch/), and set `uzh_fpv_davis` in `roots.yaml` to
the folder that contains them:

```
<uzh_fpv_davis>/<sequence>_davis_with_gt/
    img/  images.txt  events.txt  groundtruth.txt
```

Preprocessing undistorts the frames and converts the events to HDF5:

```bash
python scripts/preprocess.py --dataset uzh_fpv_davis
```

### HKU

We use two datasets from
[arclab-hku/Event_based_VO-VIO-SLAM](https://github.com/arclab-hku/Event_based_VO-VIO-SLAM):
HKU monocular, the `vicon_*` bags under "Dataset for Monocular EVIO", and HKU stereo,
the `hku_*` bags under "Dataset for Stereo EVIO".

Both come as ROS1 bags, so you first extract them with `scripts/extract_bags.py`. This
script needs a Python environment with ROS1's `rosbag`, which the `dapevo` environment
does not have:

```bash
python scripts/extract_bags.py vicon_hdr1.bag -o /path/to/hku/extracted
python scripts/extract_bags.py hku_agg_flip.bag -o /path/to/hku_stereo/extracted \
    --image-match davis_left
```

Then set `hku_mono` and `hku_stereo` in `roots.yaml` to the two `extracted/` folders and
preprocess them:

```bash
python scripts/preprocess.py --dataset hku_mono
python scripts/preprocess.py --dataset hku_stereo
```

HKU monocular is evaluated as in PL-EVIO: the trajectory is aligned to the ground truth
on its first 5 seconds only, and the error is measured over the whole trajectory. Pass
`--align_window_s 5` to do the same.

### MVSEC

Download the `hdf5` release from
[daniilidis-group.github.io/mvsec](https://daniilidis-group.github.io/mvsec/) and arrange
it with one folder per family. Each folder holds its sequences and its calibration zip,
which is named after the folder. Then set `mvsec` in `roots.yaml` to the `hdf5` folder:

```
<MVSEC>/hdf5/<indoor_flying|outdoor_day|outdoor_night>/
    <seq>_data.hdf5  <seq>_gt.hdf5  <folder>_calib.zip
```

Preprocessing extracts the frames of each sequence into a new folder next to the family
folders, for example `hdf5/indoor_flying1/`. The events are still read from the
downloaded files, so keep them.

```bash
python scripts/preprocess.py --dataset mvsec
```

To evaluate only the indoor sequences (or the outdoor ones, with `mvsec_outdoor.txt`):

```bash
python scripts/evaluate.py --dataset mvsec --split configs/splits/mvsec_indoor.txt
```

### Malapert

Malapert contains two lunar-descent scenes, `Cam1` and `Cam2`, introduced by
[RAMP-VO](https://github.com/uzh-rpg/rampvo). Download
[Malapert_crater.zip](https://download.ifi.uzh.ch/rpg/web/data/iros24_rampvo/datasets/Malapert_crater.zip)
(16.8 GB) and set `malapert` in `roots.yaml` to the `Malapert_crater` folder inside the
archive:

```
<malapert>/<Cam1|Cam2>/
    image_left/  timestamps.txt  pose_left.txt  events.h5  K.yaml
```

The events of `Cam1` are compressed, which makes evaluation slow. Preprocessing writes
an uncompressed copy, which evaluation then uses instead:

```bash
python scripts/preprocess.py --dataset malapert
```

## Your own data

You can run DAPEVO on your own recording with `--dataset custom`, without any
preprocessing. The RGB and event sensors must be pixel-aligned.

### 1. Arrange the sequence in one folder

```
my_sequence/
├── images/            the RGB frames
├── timestamps.txt     the time of each frame
├── calib.txt          the camera intrinsics
├── events.h5          the events
└── groundtruth.txt    the ground-truth poses (optional)
```

All times, for frames, events and ground truth alike, must come from the same clock and
be in microseconds (or in nanoseconds if you pass `--time_unit ns`).

**`images/`** holds one `.png` image per frame (pass `--rgb_ext .jpg` for another
format). The frames are put in order by the last number in their file name, for example
`000000.png, 000001.png, ...` or `frame_1.png, frame_2.png, ...`.

**`timestamps.txt`** has one timestamp per line, one line per frame, in the same order as
the frames:

```
0
33333
66667
```

**`calib.txt`** holds the camera intrinsics in pixels, `fx fy cx cy`, optionally followed
by four distortion terms, which DAPEVO then uses to undistort frames and events:

```
320.0 320.0 160.0 120.0 -0.28 0.07 0.0001 -0.0002
```

The four terms are radtan `k1 k2 p1 p2`. For a fisheye lens, give `k1 k2 k3 k4` and pass
`--distortion_model equidistant`.

**`events.h5`** is an HDF5 file with a group `events` that contains four 1-D arrays of the
same length, sorted by time:

| dataset | content |
|---|---|
| `events/x`, `events/y` | integer pixel coordinates in the frame |
| `events/t` | time of each event |
| `events/p` | polarity, `0/1` or `-1/1` |

If your events are in NumPy arrays `x, y, t, p`, you can write the file with `h5py`:

```python
import h5py

with h5py.File("my_sequence/events.h5", "w") as f:
    g = f.create_group("events")
    g["x"], g["y"], g["t"], g["p"] = x, y, t, p
```

**`groundtruth.txt`** is optional. It holds one pose per line in TUM format,
`t tx ty tz qx qy qz qw`, with positions in meters.

### 2. Run

```bash
python scripts/evaluate.py --dataset custom --sequence path/to/my_sequence --no_gt
```

The estimated trajectory and a plot of it are written to
`outputs/custom/<model>/<sequence>/`. If you have a `groundtruth.txt`, leave out
`--no_gt` to also get the trajectory errors (ATE, MPE and rotation drift).
