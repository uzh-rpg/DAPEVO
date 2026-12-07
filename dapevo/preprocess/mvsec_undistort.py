"""Stage `undistort` for MVSEC: one published HDF5 pair -> a DAPEVO sequence directory.

Only the left DAVIS346 is used. The lens is equidistant (fisheye), so `cv2.fisheye.*`
applies; rectification uses MVSEC's own `R_rect` and `P` and is checked against the
published maps. GT is `davis/left/pose` (camera-to-world), rotated into the rectified
frame. Events are not copied: `MVSECEventSource` reads the published file in place.

Writes:

    calib_undist.txt    "fx fy cx cy", rectified pinhole intrinsics, no newline
    rectify_map.h5      (H, W, 2) float32, raw pixel -> rectified coords (forward map)
    images_undistorted/ rectified APS frames, %06d.png by source index
    tss_imgs_us.txt     one int per frame, us, relative to t_offset_us
    t_offset_us.txt     absolute epoch of the relative timestamps, us
    gt_stamped.txt      8-column TUM with us timestamps
    events_source.txt   path of the published file the events are read from (written last)
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import h5py
import numpy as np

from dapevo.stream.event_source import write_rectify_map
from dapevo.stream.undistortion import forward_map

_EXPECTED_W, _EXPECTED_H = 346, 260

# Max deviation (px) allowed between our forward map and the published one.
_MAP_TOL = 1e-3

# Frames read from the HDF5 per block.
_FRAME_BLOCK = 64


@dataclass(frozen=True)
class Calib:
    """Left DAVIS346 calibration and rectification, as published in the camchain."""

    K: np.ndarray  # (3, 3) raw pinhole part
    D: np.ndarray  # (4,) equidistant k1..k4
    R: np.ndarray  # (3, 3) rectification_matrix: X_rect = R @ X_cam
    P: np.ndarray  # (3, 3) projection_matrix, left block
    W: int
    H: int


def sequence_files(data_h5: Path) -> Tuple[Path, Path]:
    """`<seq>_data.hdf5` -> its `_gt.hdf5` sibling and the family's calib zip."""
    if not data_h5.name.endswith("_data.hdf5"):
        raise ValueError(f"MVSEC sequences are named <sequence>_data.hdf5; got {data_h5.name}")
    gt = data_h5.with_name(data_h5.name.replace("_data.hdf5", "_gt.hdf5"))
    calib_zip = data_h5.parent / f"{data_h5.parent.name}_calib.zip"
    for required in (data_h5, gt, calib_zip):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required input: {required}")
    return gt, calib_zip


def sequence_name(data_h5: Path) -> str:
    """`.../indoor_flying1_data.hdf5` -> `indoor_flying1`."""
    return data_h5.name[: -len("_data.hdf5")]


def read_calib(calib_zip: Path) -> Calib:
    """The left camera's block of `camchain-imucam-<family>.yaml`, inside the zip."""
    import yaml

    with zipfile.ZipFile(str(calib_zip)) as z:
        name = next((n for n in z.namelist() if n.startswith("camchain")), None)
        if name is None:
            raise FileNotFoundError(f"No camchain YAML in {calib_zip}")
        cam = yaml.safe_load(io.BytesIO(z.read(name)))["cam0"]

    if cam["distortion_model"] != "equidistant":
        raise ValueError(
            f"{calib_zip}: cam0 is {cam['distortion_model']!r}, but only the "
            "'equidistant' model is supported."
        )
    fx, fy, cx, cy = (float(v) for v in cam["intrinsics"])
    w, h = (int(v) for v in cam["resolution"])
    if (w, h) != (_EXPECTED_W, _EXPECTED_H):
        raise ValueError(f"Expected a {_EXPECTED_W}x{_EXPECTED_H} DAVIS346, got {w}x{h}")
    return Calib(
        K=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64),
        D=np.asarray(cam["distortion_coeffs"], dtype=np.float64),
        R=np.asarray(cam["rectification_matrix"], dtype=np.float64),
        P=np.asarray(cam["projection_matrix"], dtype=np.float64)[:, :3],
        W=w,
        H=h,
    )


def verify_published_maps(calib_zip: Path, rmap: np.ndarray) -> float:
    """Compare our forward map with the release's `*_left_{x,y}_map.txt`.

    Returns the max error in px and raises above `_MAP_TOL`.
    """
    with zipfile.ZipFile(str(calib_zip)) as z:
        names = {
            suffix: next((n for n in z.namelist() if n.endswith(f"left_{suffix}_map.txt")), None)
            for suffix in ("x", "y")
        }
        if None in names.values():
            raise FileNotFoundError(f"No left_x_map.txt / left_y_map.txt in {calib_zip}")
        ref = np.stack(
            [
                np.loadtxt(io.BytesIO(z.read(names["x"]))),
                np.loadtxt(io.BytesIO(z.read(names["y"]))),
            ],
            axis=-1,
        )

    if ref.shape != rmap.shape:
        raise ValueError(f"{calib_zip}: published map is {ref.shape}, ours {rmap.shape}")
    err = float(np.abs(ref - rmap).max())
    if err > _MAP_TOL:
        raise ValueError(
            f"{calib_zip}: our rectification differs from the published maps by "
            f"{err:.4f} px (tolerance {_MAP_TOL})."
        )
    return err


def to_relative_us(t_s: np.ndarray, offset_us: int) -> np.ndarray:
    """Absolute Unix seconds (float64) to sequence-relative us. Used for every stream."""
    return np.rint(np.asarray(t_s, dtype=np.float64) * 1e6).astype(np.int64) - int(offset_us)


def probe_event_clock(events, n_probe: int = 4096) -> Tuple[float, float]:
    """Raise if strided samples of the event timestamps are not ascending.

    Window lookup binary-searches `t`, so a backward clock step would break it.
    Returns `(first, last)` in s.
    """
    n = events.shape[0]
    if n < 2:
        raise ValueError("fewer than two events in the stream")
    idx = np.unique(np.linspace(0, n - 1, min(n_probe, n)).astype(np.int64))
    t = np.asarray(events[idx, 2], dtype=np.float64)
    bad = np.flatnonzero(np.diff(t) < 0)
    if bad.size:
        i = int(idx[bad[0]])
        raise ValueError(
            f"event timestamps step backwards between index {i} and {int(idx[bad[0] + 1])} "
            f"({t[bad[0]]:.6f} s -> {t[bad[0] + 1]:.6f} s); they must be sorted."
        )
    return float(t[0]), float(t[-1])


def _check_rotations(mats: np.ndarray) -> None:
    """Raise if any GT rotation is not a proper right-handed rotation."""
    rot = mats[:, :3, :3]
    orth = np.abs(np.einsum("nji,njk->nik", rot, rot) - np.eye(3)).max()
    det = np.linalg.det(rot)
    if orth > 1e-6 or np.abs(det - 1.0).max() > 1e-3:
        raise ValueError(
            f"Ground-truth rotations are not orthonormal (max |RtR - I| = {orth:.2e}, "
            f"det in [{det.min():.6f}, {det.max():.6f}])."
        )


def gt_to_tum(poses: np.ndarray, R_rect: np.ndarray) -> np.ndarray:
    """`(N, 4, 4)` camera-to-world poses to `(N, 7)` TUM rows in the rectified frame.

    `T_world_rect = T_world_cam @ [R_rect^T | 0]`, so translations are unchanged.
    """
    from scipy.spatial.transform import Rotation

    _check_rotations(poses)
    rot = poses[:, :3, :3] @ R_rect.T
    return np.column_stack([poses[:, :3, 3], Rotation.from_matrix(rot).as_quat()])


def gt_clip(tss_imgs_us: np.ndarray, gt_us: np.ndarray) -> Tuple[int, int]:
    """`(start_index, max_packets)` selecting the frames inside the GT time window.

    Interior GT gaps are not cut.
    """
    t0, t1 = float(gt_us.min()), float(gt_us.max())
    inside = np.flatnonzero((tss_imgs_us >= t0) & (tss_imgs_us <= t1))
    if inside.size == 0:
        raise ValueError(f"No frames inside the GT window [{t0:.0f}, {t1:.0f}] µs")
    return int(inside[0]), int(inside[-1] - inside[0] + 1)


def rectify_images(data_h5: Path, out_dir: Path, c: Calib, progress_every: int) -> None:
    """Rectify every APS frame to a single-channel `images_undistorted/%06d.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(c.K, c.D, c.R, c.P, (c.W, c.H), cv2.CV_32FC1)
    every = max(1, round(progress_every / _FRAME_BLOCK)) if progress_every else 0
    with h5py.File(str(data_h5), "r") as f:
        frames = f["davis/left/image_raw"]
        n = frames.shape[0]
        for lo in range(0, n, _FRAME_BLOCK):
            block = frames[lo : min(lo + _FRAME_BLOCK, n)]
            for k, img in enumerate(block):
                cv2.imwrite(
                    str(out_dir / f"{lo + k:06d}.png"),
                    cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC),
                )
            if every and (lo // _FRAME_BLOCK) % every == 0:
                print(f"  rectified {lo}/{n} frames", flush=True)


def undistort_sequence(
    data_h5: Path, *, out_dir: Path, overwrite: bool = False, progress_every: int = 500
) -> None:
    """Stage `undistort` for one published `<seq>_data.hdf5`."""
    data_h5 = Path(data_h5).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    if out_dir == data_h5.parent:
        raise ValueError(
            f"{out_dir} holds the MVSEC release; write the output to another directory."
        )
    gt_h5, calib_zip = sequence_files(data_h5)
    out_dir.mkdir(parents=True, exist_ok=True)

    c = read_calib(calib_zip)
    rmap = forward_map(c.K, c.D, c.P, c.W, c.H, model="equidistant", r_rect=c.R)
    err = verify_published_maps(calib_zip, rmap)

    with h5py.File(str(data_h5), "r") as f:
        tss_imgs_s = f["davis/left/image_raw_ts"][:]
        n_frames = f["davis/left/image_raw"].shape[0]
        n_events = f["davis/left/events"].shape[0]
        t_ev0, t_ev1 = probe_event_clock(f["davis/left/events"])
    with h5py.File(str(gt_h5), "r") as f:
        tss_gt_s = f["davis/left/pose_ts"][:]
        poses = f["davis/left/pose"][:]

    if len(tss_imgs_s) != n_frames:
        raise ValueError(f"{data_h5.name}: {n_frames} frames but {len(tss_imgs_s)} timestamps")
    for name, tss in (("frame", tss_imgs_s), ("GT", tss_gt_s)):
        if not np.all(np.diff(tss) > 0):
            raise ValueError(f"{data_h5.name}: {name} timestamps are not strictly ascending")

    print(
        f"Sequence : {sequence_name(data_h5)}  ({n_frames} frames, {c.W}x{c.H}, "
        f"{n_events / 1e6:.1f} Mev over {t_ev1 - t_ev0:.1f} s, {len(tss_gt_s)} GT poses)"
    )
    print(f"Calib    : {calib_zip.name}, equidistant; published maps match to {err:.2e} px")

    offset_us = int(np.floor(min(tss_imgs_s[0], tss_gt_s[0], t_ev0) * 1e6))
    tss_imgs_us = to_relative_us(tss_imgs_s, offset_us)
    gt_us = to_relative_us(tss_gt_s, offset_us)
    if tss_imgs_us[0] < 0 or gt_us[0] < 0:
        raise ValueError(f"{data_h5.name}: negative relative timestamp after offsetting")

    (out_dir / "t_offset_us.txt").write_text(f"{offset_us}\n", encoding="utf-8")
    np.savetxt(str(out_dir / "tss_imgs_us.txt"), tss_imgs_us, fmt="%d")
    np.savetxt(
        str(out_dir / "gt_stamped.txt"),
        np.column_stack([gt_us.astype(np.float64), gt_to_tum(poses, c.R)]),
        fmt=["%d"] + ["%.9f"] * 7,
    )

    # No trailing newline: some readers parse the whole file as one line.
    (out_dir / "calib_undist.txt").write_text(
        f"{c.P[0, 0]} {c.P[1, 1]} {c.P[0, 2]} {c.P[1, 2]}", encoding="utf-8"
    )
    write_rectify_map(out_dir / "rectify_map.h5", rmap)

    dt_ms = float(np.median(np.diff(tss_imgs_us))) / 1e3
    start_index, max_packets = gt_clip(tss_imgs_us, gt_us)
    print(f"Frames   : median dt {dt_ms:.2f} ms ({1e3 / dt_ms:.1f} Hz)")
    print(
        f"Intrinsics: fx={c.P[0, 0]:.4f} fy={c.P[1, 1]:.4f} cx={c.P[0, 2]:.4f} cy={c.P[1, 2]:.4f}"
    )
    print(
        f"GT clip  : {sequence_name(data_h5)}: "
        f"{{start_index: {start_index}, max_packets: {max_packets}}}  "
        f"({100.0 * max_packets / n_frames:.1f}% of the recording)"
    )

    img_out = out_dir / "images_undistorted"
    n_existing = len(list(img_out.glob("*.png"))) if img_out.is_dir() else 0
    if n_existing == n_frames and not overwrite:
        print(f"Frames   : images_undistorted/ already complete ({n_existing}) — skipping")
    else:
        print(f"Frames   : rectifying {n_frames}…", flush=True)
        rectify_images(data_h5, img_out, c, progress_every)

    # Written last, so it marks the sequence as finished.
    (out_dir / "events_source.txt").write_text(f"{data_h5}\n", encoding="utf-8")
    print(f"Wrote    : {out_dir}/  (events read in place from {data_h5.name})")
