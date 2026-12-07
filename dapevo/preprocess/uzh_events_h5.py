"""Convert UZH-FPV `events.txt` into `events.h5` for on-the-fly voxelization.

A format conversion only: the same events in the same order, as a sorted array that
windowed reads can binary-search. Coordinates stay raw; `RectifiedH5EventSource` applies
`rectify_map.h5` at read time. Timestamps (Unix seconds in `events.txt`) are stored as
integer ns relative to `t_offset_us.txt`, the frame clock from `uzh_undistort`.

Output layout:

    /events/t       int64   ns, sequence-relative
    /events/x       uint16  raw sensor column (not rectified)
    /events/y       uint16  raw sensor row
    /events/p       int8    {0, 1} as published
    /events/height  int64   from rectify_map.h5
    /events/width   int64
    attrs: t_offset_us, n_events, time_unit, source, created_by
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

# Rows per read_csv chunk.
CHUNK_ROWS = 10_000_000


def _sensor_hw(seq: Path) -> tuple[int, int]:
    """Sensor `(H, W)` from `rectify_map.h5`."""
    with h5py.File(str(seq / "rectify_map.h5"), "r") as h5:
        shape = h5["rectify_map"].shape
    if len(shape) != 3 or shape[2] != 2:
        raise ValueError(f"rectify_map must be (H, W, 2), got {shape} in {seq}")
    return int(shape[0]), int(shape[1])


def _read_chunks(path: Path):
    """Yield `(N, 4)` float64 blocks of `events.txt` in file order.

    Keep `float_precision="round_trip"`: the default parser can be off by one ULP.
    """
    import pandas as pd

    reader = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        dtype=np.float64,
        float_precision="round_trip",
        chunksize=CHUNK_ROWS,
    )
    for chunk in reader:
        arr = chunk.to_numpy()
        if arr.shape[1] != 4:
            raise ValueError(f"{path}: expected 4 columns (t x y polarity), got {arr.shape[1]}")
        yield arr


def convert_sequence(
    seq: Path, *, out_dir: "Path | None" = None, overwrite: bool = False, verbose: bool = True
) -> Path:
    """Write `<out_dir>/events.h5` from `<seq>/events.txt` and return its path.

    `out_dir` (default: `seq`) must hold the `undistort` stage's `t_offset_us.txt` and
    `rectify_map.h5`.
    """
    out_dir = Path(out_dir) if out_dir is not None else seq
    src = seq / "events.txt"
    dst = out_dir / "events.h5"
    if not src.is_file():
        raise FileNotFoundError(f"no events.txt in {seq}")
    if dst.exists() and not overwrite:
        if verbose:
            print(f"[skip] {dst} exists (pass --overwrite to rebuild)")
        return dst

    t_offset_us = int(np.loadtxt(str(out_dir / "t_offset_us.txt")))
    H, W = _sensor_hw(out_dir)

    # Written under a temporary name and renamed on success.
    tmp = dst.with_suffix(".h5.partial")

    # Contiguous, uncompressed output is fast to binary-search but cannot be resized, so
    # everything is accumulated in RAM and written once.
    cols_t: list = []
    cols_x: list = []
    cols_y: list = []
    cols_p: list = []
    n_total = 0
    t_last = -np.inf

    for arr in _read_chunks(src):
        # Multiply, then subtract, as `uzh_undistort` does for the frames: same float64 rounding.
        t_us = arr[:, 0] * 1e6
        t_us -= t_offset_us
        t_ns = np.rint(t_us * 1e3).astype(np.int64)
        xs, ys, ps = arr[:, 1], arr[:, 2], arr[:, 3]

        # The rectification LUT is indexed without clipping, so reject out-of-range coords now.
        if xs.min() < 0 or xs.max() > W - 1 or ys.min() < 0 or ys.max() > H - 1:
            raise ValueError(
                f"{src}: event coords outside the {H}x{W} sensor "
                f"(x [{xs.min()}, {xs.max()}], y [{ys.min()}, {ys.max()}])"
            )
        if not np.all(np.diff(t_ns) >= 0) or t_ns[0] < t_last:
            raise ValueError(
                f"{src}: timestamps are not non-decreasing; H5EventSource's "
                "binary search requires a sorted t."
            )
        t_last = int(t_ns[-1])

        cols_t.append(t_ns)
        cols_x.append(xs.astype(np.uint16, copy=False))
        cols_y.append(ys.astype(np.uint16, copy=False))
        cols_p.append(ps.astype(np.int8, copy=False))
        n_total += t_ns.shape[0]
        if verbose:
            print(f"  {seq.name}: {n_total / 1e6:.1f}M events", flush=True)

    if n_total == 0:
        raise ValueError(f"{src}: no events parsed")

    with h5py.File(str(tmp), "w") as h5:
        grp = h5.create_group("events")
        for name, cols, dtype in (
            ("t", cols_t, np.int64),
            ("x", cols_x, np.uint16),
            ("y", cols_y, np.uint16),
            ("p", cols_p, np.int8),
        ):
            grp.create_dataset(
                name,
                data=np.concatenate(cols).astype(dtype, copy=False),
                chunks=None,
                compression=None,
            )
            cols.clear()  # free memory as we go
        grp.create_dataset("height", data=np.int64(H))
        grp.create_dataset("width", data=np.int64(W))
        h5.attrs["t_offset_us"] = t_offset_us
        h5.attrs["n_events"] = n_total
        h5.attrs["time_unit"] = "ns"
        h5.attrs["source"] = str(src)
        h5.attrs["created_by"] = "dapevo/preprocess/uzh_events_h5.py"

    os.replace(tmp, dst)
    if verbose:
        size_gb = dst.stat().st_size / 1e9
        print(f"[done] {dst}  {n_total / 1e6:.1f}M events, {size_gb:.2f} GB", flush=True)
    return dst
