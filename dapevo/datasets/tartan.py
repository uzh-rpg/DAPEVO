"""TartanEvent: the training set and the synthetic benchmark.

Preprocessing only: `voxelize` builds the prevoxelized voxels that training and
evaluation read. Evaluation has its own driver, `scripts/evaluate_tartanevent.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dapevo.datasets.spec import PreprocessSpec

# TartanEvent runs at 30 Hz, and every training voxel spans one frame interval.
TRAINING_WINDOW_MS = 1000.0 / 30.0

# TartanAir's fixed pinhole intrinsics (fx, fy, cx, cy).
TARTAN_INTRINSICS = np.array([320.0, 320.0, 320.0, 240.0], dtype=np.float32)

# NED -> XYZ on a 7-col `X Y Z QX QY QZ QW` row: position `(N,E,D) -> (E,D,N)` and the
# quaternion's vector part permuted the same way, so rotations and positions share a frame.
NED_TO_XYZ_PERM = [1, 2, 0, 4, 5, 3, 6]


def _events(spec, args, seq):
    from dapevo.stream.event_source import H5EventSource

    # Resolution comes from the file; coordinates are already in the image plane.
    return H5EventSource(
        seq / "events.h5",
        group="events",
        time_unit="ns",
        warn_if_compressed=False,
        clip_coords=False,
    )


def _discover(root):
    """Every directory holding both an event file and frame timestamps."""
    return [
        p.parent for p in sorted(root.rglob("events.h5")) if (p.parent / "timestamps.txt").is_file()
    ]


PREPROCESS_SPEC = PreprocessSpec(
    key="tartan",
    label="TartanEvent",
    image_dir="image_left",
    timestamps="timestamps.txt",
    ts_unit="ns",
    event_source=_events,
    discover=_discover,
    # Keep <scene>/<Easy|Hard>/<P00N> under --out_root: the last component alone is not
    # unique, and training looks for sequences three levels below the prevox root.
    out_name=lambda seq: str(Path(*seq.parts[-3:])),
)
