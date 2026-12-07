"""The specs shared by `hku_mono` and `hku_stereo`, which differ only in their `Rig`.

Events are voxelized at run time from `events_undistorted.h5`, whose coordinates are
already rectified, so a plain `H5EventSource` reads it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dapevo.datasets.spec import DatasetEvalSpec, PreprocessSpec
from dapevo.preprocess.hku_undistort import Rig

_EVENTS = "events_undistorted.h5"


def _eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--drop_invalid_rgb",
        action="store_true",
        help="Drop the RGB of frames that were recorded truncated (raw image not "
        "346x260). DAPEVO tracks those packets on events alone; DPVO skips them.",
    )


def specs(
    rig: Rig, *, name: str, preprocess_label: str, sync_max_diff: float = 0.01
) -> "tuple[DatasetEvalSpec, PreprocessSpec]":
    """`(EVAL_SPEC, PREPROCESS_SPEC)` for one HKU rig; `name` is e.g. `HKU-mono`."""

    def _prepare(args: argparse.Namespace) -> None:
        """Point the online reader at the converted event file."""
        if args.sequence is not None and bool(getattr(args, "drop_invalid_rgb", False)):
            from dapevo.preprocess.hku_undistort import invalid_raw_frames

            # Matched by basename: the undistorted listing can be shorter than the raw one.
            args.inputs.invalid_rgb_names = set(
                invalid_raw_frames(Path(args.sequence).resolve(), rig=rig)
            )

        if args.sequence is None or not args.inputs.needs_events:
            return
        seq = Path(args.sequence).resolve()
        args.inputs.raw_events = str(seq / _EVENTS)
        args.inputs.time_unit = "us"
        if not Path(args.inputs.raw_events).is_file():
            raise FileNotFoundError(
                f"{args.inputs.raw_events} not found. Build it once with\n"
                f"    python scripts/preprocess.py --dataset {rig.key}"
            )

    def _event_source(args: argparse.Namespace):
        from dapevo.stream.event_source import H5EventSource

        # Coordinates are already rectified and in-frame, so no LUT and no clip.
        return H5EventSource(
            args.inputs.raw_events, group="events", time_unit="us", clip_coords=False
        )

    def _resolve_gt(args: argparse.Namespace, sequence: Path) -> Path:
        if args.groundtruth is not None:
            return Path(args.groundtruth).resolve()
        p = (sequence / "gt_stamped.txt").resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{name} GT not found: {p}. Pass --groundtruth explicitly.")
        return p

    def _undistort(spec, args, seq, out_dir):
        from dapevo.preprocess.hku_undistort import undistort_sequence

        undistort_sequence(
            seq,
            rig=rig,
            out_dir=out_dir,
            overwrite=args.overwrite,
            progress_every=args.progress_every,
        )

    def _events_h5(spec, args, seq, out_dir):
        from dapevo.preprocess.hku_events_h5 import convert_sequence

        convert_sequence(seq, rig=rig, out_dir=out_dir, overwrite=args.overwrite)

    eval_spec = DatasetEvalSpec(
        name=name,
        label=f"{name} DAPEVO",
        prepare=_prepare,
        resolve_gt=_resolve_gt,
        event_source_factory=_event_source,
        sync_max_diff=sync_max_diff,
        add_args=_eval_args,
    )
    preprocess_spec = PreprocessSpec(
        key=rig.key,
        label=preprocess_label,
        stages=("undistort", "events_h5"),
        stage_impls={"undistort": _undistort, "events_h5": _events_h5},
        image_dir="images_undistorted",
        timestamps="tss_imgs_us.txt",
        ts_unit="us",
        done_marker=_EVENTS,
        # Only folders with this camera's event file are sequences (skips e.g. `logs/`).
        discover=lambda root: sorted(
            p for p in root.iterdir() if (p / rig.cam_dir / "events.h5").is_file()
        ),
    )
    return eval_spec, preprocess_spec
