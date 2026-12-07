"""TartanEvent-competition: the AICrowd TartanAir SLAM mono subset.

Same on-disk layout as TartanEvent. Events come from prevoxelized voxels (`--stage
voxelize`) if present, else are voxelized at run time from `events_uncompressed.h5`
(`--stage decompress_events`) or the slower compressed `events.h5`. Frame and event
clocks are in ns. GT is `pose_left.txt`: one NED pose per frame, no timestamps.

    python scripts/evaluate.py --sequence tartan_competition:ME000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dapevo.datasets.spec import UNCOMPRESSED_EVENTS, DatasetEvalSpec, PreprocessSpec
from dapevo.datasets.tartan import NED_TO_XYZ_PERM, TRAINING_WINDOW_MS

_EVENTS = UNCOMPRESSED_EVENTS
_VOXELS = "voxels"
_VOXEL_TIMESTAMPS = "event_timestamps_us.txt"
_POSES = "pose_left.txt"
_TIMESTAMPS = "timestamps.txt"


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--voxelize_online",
        action="store_true",
        help="Voxelize the events even when prevoxelized voxels exist.",
    )


def _prepare(args: argparse.Namespace) -> None:
    """Point the reader at the prevoxelized voxels or, without them, at the event file."""
    args.inputs.time_unit = "ns"
    if args.sequence is None or not args.inputs.needs_events:
        return
    seq = Path(args.sequence).resolve()
    if (seq / _VOXELS).is_dir() and not args.voxelize_online:
        args.inputs.vox_dir = str(seq / _VOXELS)
        args.inputs.vox_timestamps = str(seq / _VOXEL_TIMESTAMPS)
        return
    events = seq / _EVENTS if (seq / _EVENTS).is_file() else seq / "events.h5"
    if not events.is_file():
        raise FileNotFoundError(f"{seq} has no prevoxelized voxels ({_VOXELS}/) and no events.h5.")
    args.inputs.raw_events = str(events)


def _event_source(args: argparse.Namespace):
    from dapevo.stream.event_source import H5EventSource

    # Coordinates are already in the image plane; H/W come from the file.
    return H5EventSource(args.inputs.raw_events, group="events", time_unit="ns", clip_coords=False)


def _resolve_gt(args: argparse.Namespace, sequence: Path) -> Path:
    """Stamped 8-col TUM GT (µs, XYZ) from `pose_left.txt` + `timestamps.txt`.

    Written to the run's output directory, at the full frame rate regardless of clipping.
    """
    if args.groundtruth is not None:
        return Path(args.groundtruth).resolve()

    import numpy as np

    from dapevo.evaluation.trajectory_io import gt_from_pose_left

    poses = sequence / _POSES
    tss = sequence / _TIMESTAMPS
    for p in (poses, tss):
        if not p.is_file():
            raise FileNotFoundError(f"TartanEvent-competition GT needs {p}, which is missing.")
    tss_us = np.loadtxt(str(tss), dtype=np.float64).reshape(-1) * 1e-3  # ns -> µs
    dst = Path(args.output_dir) / "stamped_groundtruth_us.txt"
    return gt_from_pose_left(poses, tss_us, dst, perm=NED_TO_XYZ_PERM)


EVAL_SPEC = DatasetEvalSpec(
    name="TartanEvent-competition",
    label="TartanEvent-competition DAPEVO",
    prepare=_prepare,
    resolve_gt=_resolve_gt,
    add_args=_add_args,
    event_source_factory=_event_source,
    training_window_ms=TRAINING_WINDOW_MS,
)


def _compressed_events(spec, args, seq: Path):
    from dapevo.stream.event_source import H5EventSource

    return H5EventSource(
        seq / "events.h5",
        group="events",
        time_unit="ns",
        warn_if_compressed=False,
        clip_coords=False,
    )


# No default stage: both take a lot of disk (sizes in DATASETS.md).
PREPROCESS_SPEC = PreprocessSpec(
    key="tartan_competition",
    label="TartanEvent-competition",
    stages=(),
    optional_stages={"voxelize": f"{_VOXELS}/*.h5", "decompress_events": UNCOMPRESSED_EVENTS},
    image_dir="image_left",
    timestamps=_TIMESTAMPS,
    ts_unit="ns",
    event_source=_compressed_events,
    vox_dir=_VOXELS,
    rgb_link_dir=None,
    discover=lambda root: sorted(p.parent for p in root.rglob("events.h5")),
)
