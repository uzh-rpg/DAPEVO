"""MVSEC: the left DAVIS346 of the multi-vehicle stereo event set.

Events are read in place from the published `<seq>_data.hdf5` and rectified through
`rectify_map.h5`; `events_source.txt` records which file to read. Preprocessing writes
only the frames and sidecar files. Calibration and GT conventions are in
`dapevo.preprocess.mvsec_undistort`.

    python scripts/evaluate.py --sequence mvsec:indoor_flying1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dapevo.datasets.spec import DatasetEvalSpec, PreprocessSpec

_SOURCE = "events_source.txt"


def _prepare(args: argparse.Namespace) -> None:
    """Point the online reader at the published file the frames were extracted from."""
    if args.sequence is None or not args.inputs.needs_events:
        return
    seq = Path(args.sequence).resolve()
    source = seq / _SOURCE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} not found. Preprocess MVSEC once with\n"
            "    python scripts/preprocess.py --dataset mvsec"
        )
    args.inputs.raw_events = source.read_text(encoding="utf-8").strip()
    args.inputs.time_unit = "us"
    if not Path(args.inputs.raw_events).is_file():
        raise FileNotFoundError(
            f"{source} points to {args.inputs.raw_events}, which does not exist. "
            "Re-run the preprocessing or edit that file."
        )


def _event_source(args: argparse.Namespace):
    from dapevo.stream.event_source import MVSECEventSource

    seq = Path(args.sequence).resolve()
    offset_us = int(np.loadtxt(str(seq / "t_offset_us.txt")).astype(np.int64))
    return MVSECEventSource(args.inputs.raw_events, seq / "rectify_map.h5", offset_us)


def _resolve_gt(args: argparse.Namespace, sequence: Path) -> Path:
    if args.groundtruth is not None:
        return Path(args.groundtruth).resolve()
    p = (sequence / "gt_stamped.txt").resolve()
    if not p.is_file():
        raise FileNotFoundError(f"MVSEC GT not found: {p}. Pass --groundtruth explicitly.")
    return p


EVAL_SPEC = DatasetEvalSpec(
    name="MVSEC",
    label="MVSEC DAPEVO",
    prepare=_prepare,
    resolve_gt=_resolve_gt,
    event_source_factory=_event_source,
    # 1.5x the 50 ms interval of the sparsest GT here (20 Hz, outdoor sequences).
    sync_max_diff=0.075,
)


# Preprocessing


def _undistort(spec, args, seq, out_dir):
    from dapevo.preprocess.mvsec_undistort import undistort_sequence

    undistort_sequence(
        seq, out_dir=out_dir, overwrite=args.overwrite, progress_every=args.progress_every
    )


def _out_name(seq: Path) -> str:
    """`indoor_flying/indoor_flying1_data.hdf5` -> `indoor_flying1`."""
    return seq.name[: -len("_data.hdf5")]


PREPROCESS_SPEC = PreprocessSpec(
    key="mvsec",
    label="MVSEC (DAVIS346, left)",
    stages=("undistort",),
    stage_impls={"undistort": _undistort},
    image_dir="images_undistorted",
    timestamps="tss_imgs_us.txt",
    ts_unit="us",
    done_marker=_SOURCE,
    # A sequence is one published file, not a directory, so its output goes next to the
    # family folders: <root>/indoor_flying/indoor_flying1_data.hdf5 -> <root>/indoor_flying1/
    discover=lambda root: sorted(root.glob("*/*_data.hdf5")),
    out_name=_out_name,
    default_out_dir=lambda seq: seq.parent.parent / _out_name(seq),
)
