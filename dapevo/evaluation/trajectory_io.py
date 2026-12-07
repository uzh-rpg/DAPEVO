"""TUM trajectory files (`t x y z qx qy qz qw`): reading, writing, and GT from `pose_left.txt`."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def read_tum_8col(path) -> np.ndarray:
    """Read an 8-column TUM-style `t x y z q0 q1 q2 q3` file into an `(N, 8)` array."""
    rows: list[list[float]] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        rows.append([float(x) for x in parts[:8]])
    if not rows:
        raise ValueError(f"No valid pose rows in {path}")
    return np.asarray(rows, dtype=np.float64)


def write_trajectory_tum(path: Path, poses, tstamps) -> None:
    """Write one `t tx ty tz qx qy qz qw` line per pose."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ts, pose in zip(tstamps, poses):
            x, y, z, qx, qy, qz, qw = pose.tolist()
            f.write(f"{ts:.6f} {x:.6f} {y:.6f} {z:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")


_HEADER = "# timestamp[us] px py pz qx qy qz qw\n"


def _write_tum_us(rows: np.ndarray, dst: Path) -> Path:
    """Write an (N, 8) array (col 0 already in µs) as an 8-col TUM file."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(_HEADER)
        for row in rows:
            f.write(f"{row[0]:.6f} " + " ".join(f"{v:.9f}" for v in row[1:]) + "\n")
    return dst


def gt_from_pose_left(
    pose_file: Path, tss_us: Iterable[float], dst: Path, perm: "Iterable[int] | None" = None
) -> Path:
    """Build µs TUM GT from a 7-col, timestamp-less `pose_left.txt`.

    Row i (`X Y Z QX QY QZ QW`) is paired with frame timestamp i (µs). `perm` reorders
    the seven columns for another axis convention (TartanAir is NED); it must permute
    the position and the quaternion's vector part alike.
    """
    pose = np.loadtxt(str(pose_file), dtype=np.float64)
    if pose.ndim == 1:
        pose = pose.reshape(1, -1)
    if pose.shape[1] != 7:
        raise ValueError(f"pose_left.txt must have 7 cols (X Y Z QX QY QZ QW), got {pose.shape[1]}")
    if perm is not None:
        pose = pose[:, list(perm)]
    tss = np.asarray(list(tss_us), dtype=np.float64)
    n = min(pose.shape[0], tss.shape[0])
    rows = np.column_stack([tss[:n], pose[:n]])
    return _write_tum_us(rows, dst)
