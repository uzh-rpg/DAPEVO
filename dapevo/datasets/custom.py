"""Your own recording, read as it is: frames, their timestamps, a calibration and events.

    my_sequence/
    ├── images/            numbered frames (`--rgb_ext`, default .png); or img/
    ├── timestamps.txt     one per frame
    ├── calib.txt          fx fy cx cy [d1 d2 d3 d4]
    ├── events.h5          x, y, t, p under `events`; not needed by configs/model/dpvo.yaml
    └── groundtruth.txt    optional, TUM rows `t tx ty tz qx qy qz qw`

All times share one clock and one unit, µs or `--time_unit ns`. With distortion terms in
`calib.txt` (radtan, or fisheye with `--distortion_model equidistant`), frames and events
are undistorted as they are read, so the two sensors must share a pixel array.

    python scripts/evaluate.py --dataset custom --sequence path/to/my_sequence --no_gt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dapevo.datasets.spec import DatasetEvalSpec
from dapevo.stream.undistortion import (
    LENS_MODELS,
    cropped_camera_matrix,
    forward_map,
    frame_maps,
    read_calib,
)

_IMAGE_DIRS = ("images", "img")
_CALIB = "calib.txt"
_EVENTS = "events.h5"
_GT = "groundtruth.txt"


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--time_unit",
        choices=("us", "ns"),
        default="us",
        help="Unit of timestamps.txt, the events' t and groundtruth.txt.",
    )
    parser.add_argument(
        "--distortion_model",
        choices=LENS_MODELS,
        default="radtan",
        help="Lens model of the four distortion terms in calib.txt.",
    )


def _frame_size(rgb_dir: Path, ext: str) -> "tuple[int, int]":
    import cv2

    first = next(iter(sorted(rgb_dir.glob(f"*{ext}"))), None)
    if first is None:
        raise FileNotFoundError(f"no '*{ext}' frames in {rgb_dir}")
    h, w = cv2.imread(str(first)).shape[:2]
    return h, w


def _prepare(args: argparse.Namespace) -> None:
    """Set the paths, the pinhole intrinsics and, with distortion, the two undistortion maps."""
    if args.sequence is None:
        return
    seq = Path(args.sequence).resolve()
    if not args.rgb_dir:
        found = [seq / n for n in _IMAGE_DIRS if (seq / n).is_dir()]
        if not found:
            raise FileNotFoundError(f"{seq} has no images/ or img/ folder; pass --rgb_dir.")
        args.rgb_dir = str(found[0])
    args.timestamps = args.timestamps or str(seq / "timestamps.txt")
    args.inputs.time_unit = args.time_unit
    for p, what in (
        (seq / _CALIB, "fx fy cx cy [d1 d2 d3 d4]"),
        (Path(args.timestamps), "one timestamp per frame"),
    ):
        if not p.is_file():
            raise FileNotFoundError(
                f"{p} is not there ({what}). --dataset custom expects "
                "the layout in dapevo/datasets/custom.py."
            )

    k, d = read_calib(seq / _CALIB)
    args.inputs.frame_hw = h, w = _frame_size(Path(args.rgb_dir), args.rgb_ext)
    args.inputs.rgb_remap = args.inputs.event_lut = None
    model = args.distortion_model
    if np.any(d):
        k_new = cropped_camera_matrix(k, d, w, h, model)
        args.inputs.rgb_remap = frame_maps(k, d, k_new, w, h, model)
        args.inputs.event_lut = forward_map(k, d, k_new, w, h, model)
        k = k_new
    args.intrinsics = [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]
    pinhole = f"pinhole fx fy cx cy = {[round(v, 2) for v in args.intrinsics]}"
    print(
        f"[data] {_CALIB}: {model} lens, frames and events are undistorted while loading, "
        f"to {pinhole}"
        if args.inputs.rgb_remap is not None
        else f"[data] {_CALIB}: {pinhole}, no distortion"
    )

    if not args.inputs.needs_events:
        return
    if not (seq / _EVENTS).is_file():
        raise FileNotFoundError(
            f"{seq / _EVENTS} is not there; configs/model/dpvo.yaml runs on the frames alone."
        )
    args.inputs.raw_events = str(seq / _EVENTS)


def _event_source(args: argparse.Namespace):
    from dapevo.stream.event_source import H5EventSource, RectifiedH5EventSource

    if args.inputs.event_lut is not None:
        return RectifiedH5EventSource(
            args.inputs.raw_events, args.inputs.event_lut, time_unit=args.time_unit
        )
    h, w = args.inputs.frame_hw
    return H5EventSource(
        args.inputs.raw_events, time_unit=args.time_unit, H=h, W=w, clip_coords=False
    )


def _resolve_gt(args: argparse.Namespace, sequence: Path) -> Path:
    """`groundtruth.txt`, rewritten in µs into the run's output directory if it is in ns."""
    gt = Path(args.groundtruth or sequence / _GT).resolve()
    if not gt.is_file():
        raise FileNotFoundError(f"{gt} is not there; pass --no_gt to only write the trajectory.")
    if args.time_unit == "us":
        return gt
    rows = np.loadtxt(str(gt), dtype=np.float64, ndmin=2)
    rows[:, 0] *= 1e-3
    dst = Path(args.output_dir) / "groundtruth_us.txt"
    np.savetxt(str(dst), rows, fmt=["%.3f"] + ["%.9f"] * 7)
    return dst


EVAL_SPEC = DatasetEvalSpec(
    name="custom",
    label="DAPEVO",
    prepare=_prepare,
    resolve_gt=_resolve_gt,
    add_args=_add_args,
    event_source_factory=_event_source,
)
