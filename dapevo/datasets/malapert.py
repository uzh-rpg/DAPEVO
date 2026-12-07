"""Malapert: two lunar-descent scenes, `Cam1` and `Cam2`, in the TartanEvent layout.

Events are voxelized at run time from `events_uncompressed.h5` (written by
`scripts/preprocess.py`), or from the slower compressed `events.h5`. Frame and event
clocks are in ns. GT is `pose_left.txt`: one pose per frame, no timestamps, so pose
row i is paired with frame i.

    python scripts/evaluate.py --sequence malapert:Cam1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dapevo.datasets.spec import UNCOMPRESSED_EVENTS, DatasetEvalSpec, PreprocessSpec
from dapevo.stream.event_source import read_cam0_kyaml

_EVENTS = UNCOMPRESSED_EVENTS
_POSES = "pose_left.txt"
_TIMESTAMPS = "timestamps.txt"
_CALIB = "K.yaml"


def _prepare(args: argparse.Namespace) -> None:
    """Read the intrinsics off `K.yaml` and declare the nanosecond clock."""
    args.inputs.time_unit = "ns"
    # Lunar-descent trajectories read better in the x-z plane.
    if "--plot_plane" not in sys.argv:
        args.plot_plane = "xz"
    if args.sequence is None:
        return

    seq = Path(args.sequence).resolve()
    intr, h, w = read_cam0_kyaml(seq / _CALIB)
    args.intrinsics = intr
    args.intrinsics_file = None
    args.inputs.frame_hw = (h, w)

    if not args.inputs.needs_events:
        return
    events = seq / _EVENTS if (seq / _EVENTS).is_file() else seq / "events.h5"
    if not events.is_file():
        raise FileNotFoundError(f"{events} is not there. Malapert is voxelized online from it.")
    args.inputs.raw_events = str(events)


def _event_source(args: argparse.Namespace):
    from dapevo.stream.event_source import H5EventSource

    h, w = args.inputs.frame_hw
    return H5EventSource(
        args.inputs.raw_events, group="events", time_unit="ns", H=h, W=w, clip_coords=True
    )


def _resolve_gt(args: argparse.Namespace, sequence: Path) -> Path:
    """Stamped 8-col TUM GT (µs) from the timestamp-less `pose_left.txt`."""
    if args.groundtruth is not None:
        return Path(args.groundtruth).resolve()

    import numpy as np

    from dapevo.evaluation.trajectory_io import gt_from_pose_left

    poses, tss = sequence / _POSES, sequence / _TIMESTAMPS
    for p in (poses, tss):
        if not p.is_file():
            raise FileNotFoundError(f"Malapert GT needs {p}, which is missing.")
    tss_us = np.loadtxt(str(tss), dtype=np.float64).reshape(-1) * 1e-3  # ns -> µs
    dst = Path(args.output_dir) / "stamped_groundtruth_us.txt"
    return gt_from_pose_left(poses, tss_us, dst)


EVAL_SPEC = DatasetEvalSpec(
    name="MoonLanding_Malapert",
    label="Malapert DAPEVO",
    prepare=_prepare,
    resolve_gt=_resolve_gt,
    event_source_factory=_event_source,
    sync_max_diff=0.3,  # 5 Hz GT
)


PREPROCESS_SPEC = PreprocessSpec(
    key="malapert",
    label="Malapert",
    stages=("decompress_events",),
    discover=lambda root: sorted(p.parent for p in root.rglob("events.h5")),
    done_marker=UNCOMPRESSED_EVENTS,
)
