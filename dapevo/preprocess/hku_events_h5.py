"""Stage `events_h5` for the HKU rigs: `<cam_dir>/events.h5` -> `events_undistorted.h5`.

Event coordinates are rectified once through the forward LUT from `hku_undistort`; events
that land outside the rectified frame are dropped. Timestamps become us relative to
`t_offset_us.txt`. The output is contiguous and uncompressed, for fast windowed reads.

Output layout:

    /events/t       int64    us, sequence-relative
    /events/x       float32  rectified column
    /events/y       float32  rectified row
    /events/p       uint8    {0, 1} as published
    /events/height  int64
    /events/width   int64
    attrs: t_offset_us, n_events, n_dropped_unsynced, n_dropped_out_of_frame,
           time_unit, source, created_by
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from dapevo.stream.event_source import read_rectify_map

from .hku_undistort import MONO, Rig, first_usable_event, to_relative_us

# Events per read block.
CHUNK = 1 << 22


def convert_sequence(
    seq: Path,
    *,
    rig: Rig = MONO,
    out_dir: "Path | None" = None,
    overwrite: bool = False,
    chunk: int = CHUNK,
    progress_every: int = 10,
) -> Path:
    """Write `<out_dir>/events_undistorted.h5` and return its path.

    Applies the `first_usable_event` clock repair; raises if `t` still decreases anywhere.
    """
    seq = Path(seq).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve() if out_dir else seq
    src = seq / rig.cam_dir / "events.h5"
    dst = out_dir / "events_undistorted.h5"
    if not src.is_file():
        raise FileNotFoundError(f"no {rig.cam_dir}/events.h5 in {seq}")
    if dst.exists() and not overwrite:
        print(f"[skip] {dst} exists (pass --overwrite to rebuild)")
        return dst

    offset_ns = int(np.loadtxt(str(out_dir / "t_offset_us.txt")).astype(np.int64)) * 1000
    rmap = read_rectify_map(out_dir / "rectify_map.h5")
    H, W = int(rmap.shape[0]), int(rmap.shape[1])
    i0, _, n_total = first_usable_event(src, chunk)
    n_in = n_total - i0
    if n_in <= 0:
        raise ValueError(f"No usable events left in {src} after dropping {i0}.")

    tmp = dst.with_suffix(".h5.partial")
    cols_t: list = []
    cols_x: list = []
    cols_y: list = []
    cols_p: list = []
    n_kept = 0
    t_last = -(1 << 62)

    with h5py.File(str(src), "r") as fi:
        t_in, x_in, y_in, p_in = fi["t"], fi["x"], fi["y"], fi["p"]
        for lo in range(0, n_in, chunk):
            hi = min(lo + chunk, n_in)
            t_us = to_relative_us(np.asarray(t_in[i0 + lo : i0 + hi], dtype=np.int64), offset_ns)
            if np.any(np.diff(t_us) < 0) or t_us[0] < t_last:
                raise ValueError(
                    f"{src}: event timestamps are not non-decreasing around index {i0 + lo}."
                )
            if t_us[0] < 0:
                raise ValueError(f"{src}: negative relative timestamp at {i0 + lo}.")
            t_last = int(t_us[-1])

            xs = np.clip(np.asarray(x_in[i0 + lo : i0 + hi], dtype=np.int32), 0, W - 1)
            ys = np.clip(np.asarray(y_in[i0 + lo : i0 + hi], dtype=np.int32), 0, H - 1)
            rect = rmap[ys, xs]
            keep = (
                (rect[:, 0] >= 0)
                & (rect[:, 0] <= W - 1)
                & (rect[:, 1] >= 0)
                & (rect[:, 1] <= H - 1)
            )

            cols_t.append(t_us[keep])
            cols_x.append(rect[keep, 0])
            cols_y.append(rect[keep, 1])
            cols_p.append(np.asarray(p_in[i0 + lo : i0 + hi], dtype=np.uint8)[keep])
            n_kept += int(keep.sum())
            if progress_every and (lo // chunk) % progress_every == 0:
                print(f"  {seq.name}: {hi / 1e6:.1f}M/{n_in / 1e6:.1f}M events", flush=True)

    if n_kept == 0:
        raise ValueError(f"{src}: every event fell outside the rectified frame.")

    with h5py.File(str(tmp), "w") as h5:
        grp = h5.create_group("events")
        for name, cols, dtype in (
            ("t", cols_t, np.int64),
            ("x", cols_x, np.float32),
            ("y", cols_y, np.float32),
            ("p", cols_p, np.uint8),
        ):
            grp.create_dataset(
                name,
                data=np.concatenate(cols).astype(dtype, copy=False),
                chunks=None,
                compression=None,
            )
            cols.clear()
        grp.create_dataset("height", data=np.int64(H))
        grp.create_dataset("width", data=np.int64(W))
        h5.attrs["t_offset_us"] = np.int64(offset_ns // 1000)
        h5.attrs["n_events"] = np.int64(n_kept)
        h5.attrs["n_dropped_unsynced"] = np.int64(i0)
        h5.attrs["n_dropped_out_of_frame"] = np.int64(n_in - n_kept)
        h5.attrs["time_unit"] = "us"
        h5.attrs["source"] = str(src)
        h5.attrs["created_by"] = "dapevo/preprocess/hku_events_h5.py"

    os.replace(tmp, dst)
    dropped = 100.0 * (n_in - n_kept) / n_in
    print(
        f"[done] {dst}  {n_kept / 1e6:.1f}M events, {dst.stat().st_size / 1e9:.2f} GB "
        f"({dropped:.1f}% outside the rectified frame)",
        flush=True,
    )
    return dst
