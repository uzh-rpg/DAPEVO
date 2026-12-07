"""UZH-FPV (DAVIS346) evaluation and preprocessing spec.

Events are voxelized online from `events.h5`, a binary conversion of the published
`events.txt` that keeps raw sensor coordinates; `rectify_map.h5` is applied at read
time. GT is `stamped_groundtruth_us_cam.txt`, in the camera frame with µs timestamps.

    python scripts/evaluate.py --sequence uzh_fpv_davis:indoor_forward_3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dapevo.datasets.spec import DatasetEvalSpec, PreprocessSpec


def _prepare(args: argparse.Namespace) -> None:
    """Point the online voxelizer at the sequence's `events.h5` and `rectify_map.h5`."""
    if args.sequence is None or not args.inputs.needs_events:
        return
    seq = Path(args.sequence).resolve()
    args.inputs.raw_events = str(seq / "events.h5")
    args.inputs.rectify_map = str(seq / "rectify_map.h5")
    args.inputs.time_unit = "us"  # the source returns µs; the store itself is ns
    if not Path(args.inputs.rectify_map).is_file():
        raise FileNotFoundError(
            f"{args.inputs.rectify_map} is not there. Run "
            "scripts/preprocess.py --dataset uzh_fpv_davis --stage undistort first."
        )
    if not Path(args.inputs.raw_events).is_file():
        raise FileNotFoundError(
            f"{args.inputs.raw_events} not found. Convert events.txt once with\n"
            "    python scripts/preprocess.py --dataset uzh_fpv_davis --stage events_h5"
        )


def _event_source(args: argparse.Namespace):
    from dapevo.stream.event_source import RectifiedH5EventSource, read_rectify_map

    # Stored in ns, on the same epoch as images_timestamps_us.txt.
    return RectifiedH5EventSource(
        args.inputs.raw_events, read_rectify_map(args.inputs.rectify_map), time_unit="ns"
    )


def _resolve_gt(args: argparse.Namespace, sequence: Path) -> Path:
    if args.groundtruth is not None:
        return Path(args.groundtruth).resolve()
    p = (sequence / "stamped_groundtruth_us_cam.txt").resolve()
    if not p.is_file():
        raise FileNotFoundError(
            f"UZH-FPV GT not found: {p}. Run scripts/preprocess.py --dataset uzh_fpv_davis "
            "--stage undistort first, or pass --groundtruth explicitly."
        )
    return p


EVAL_SPEC = DatasetEvalSpec(
    name="UZH-FPV_davis",
    label="UZH-FPV DAPEVO",
    prepare=_prepare,
    resolve_gt=_resolve_gt,
    event_source_factory=_event_source,
)


# Preprocessing


def _undistort(spec, args, seq, out_dir):
    """Stage 1: undistorted frames, shared time base, camera-frame GT and `rectify_map.h5`."""
    from dapevo.preprocess.uzh_undistort import undistort_sequence

    undistort_sequence(
        seq, out_dir=out_dir, overwrite=args.overwrite, progress_every=args.progress_every
    )


def _events_h5(spec, args, seq, out_dir):
    """Stage 2: convert `events.txt` to `events.h5` so windows can be binary-searched."""
    from dapevo.preprocess.uzh_events_h5 import convert_sequence

    convert_sequence(seq, out_dir=out_dir, overwrite=args.overwrite)


# No voxelize stage: events are voxelized online from events.h5.
PREPROCESS_SPEC = PreprocessSpec(
    key="uzh_fpv_davis",
    label="UZH-FPV (DAVIS)",
    stages=("undistort", "events_h5"),
    stage_impls={"undistort": _undistort, "events_h5": _events_h5},
    image_dir="images_undistorted",
    timestamps="images_timestamps_us.txt",
    ts_unit="us",
    done_marker="events.h5",
    discover=lambda root: sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "events.txt").is_file()
    ),
)
