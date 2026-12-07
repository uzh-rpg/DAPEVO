"""Stage `undistort` for the HKU DAVIS346 rigs (hku_mono, hku_stereo): pinhole frames and GT.

The two families differ only in their `Rig`. The lens model is radtan (`k1 k2 p1 p2`),
not fisheye as in `uzh_undistort`; `alpha=0` crops to the all-valid region. Timestamps are
parsed into integer ns and shifted to a common offset. GT poses are copied as published,
with no transform into the camera frame.

Writes:

    calib_undist.txt    "fx fy cx cy", pinhole intrinsics after undistort, no newline
    rectify_map.h5      (H, W, 2) float32, raw pixel -> rectified coords (forward map)
    images_undistorted/ remapped frames, original basenames
    tss_imgs_us.txt     one int per frame, us, relative to t_offset_us
    t_offset_us.txt     absolute epoch of the relative timestamps, us
    gt_stamped.txt      8-column TUM with us timestamps
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import List, Tuple

import cv2
import h5py
import numpy as np

from dapevo.stream.event_source import write_rectify_map
from dapevo.stream.undistortion import forward_map, frame_maps, new_camera_matrix

_EXPECTED_W, _EXPECTED_H = 346, 260
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Timestamps below this (ns, year 2001) are from the DAVIS clock before it locked to wall time.
_EPOCH_NS = 10**18


@dataclass(frozen=True)
class Rig:
    """Per-family settings for one HKU camera.

    `k` is `fx, fy, cx, cy` of the raw camera and `d` the radtan coefficients in OpenCV
    order `k1, k2, p1, p2`, transcribed from the release's `calib_file`.
    """

    key: str  # registry key, for messages
    cam_dir: str  # sequence subdirectory holding images/, images.txt, events.h5
    gt_file: str  # 8-column TUM ground truth, relative to the sequence
    calib_file: str  # source of k/d, for reference only; never read
    k: Tuple[float, float, float, float]
    d: Tuple[float, float, float, float]


# hku_mono: the `vicon_*` bags, one DAVIS346, 50 Hz Vicon GT.
MONO = Rig(
    key="hku_mono",
    cam_dir="davis346",
    gt_file="dvs_vicon_gt_pose_tum.txt",
    calib_file="davis346.yaml",
    k=(259.355, 259.58, 177.005, 137.922),
    d=(-0.373464, 0.139924, -0.000309077, 0.000635965),
)

# hku_stereo: the `hku_*` bags, left camera (`cam0`), 50 Hz Vicon GT. Calibration from
# the camera block of the release's ESVIO config.
STEREO_LEFT = Rig(
    key="hku_stereo",
    cam_dir="davis_left",
    gt_file="cpy_uav_viconros_odometry_tum.txt",
    calib_file="cam0_esvio.yaml",
    k=(249.69341447817564, 248.41625664694038, 176.74240257052816, 129.47631010746218),
    d=(-0.3794794654640921, 0.15393049046270296, 0.0011400586965363895, -0.0019042695753031854),
)


def get_calib(rig: Rig = MONO) -> Tuple[np.ndarray, np.ndarray]:
    """`(K 3x3, D 4)` for the DAVIS346 of one HKU rig."""
    fx, fy, cx, cy = rig.k
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return k, np.asarray(rig.d, dtype=np.float64)


def _sec_to_ns(tok: str) -> int:
    """Decimal seconds string to integer ns, without float rounding."""
    return int(Decimal(tok).scaleb(9))


def read_images_manifest(path: Path) -> Tuple[np.ndarray, List[str]]:
    """Parse `<cam_dir>/images.txt` into `(timestamps_ns, relative names)`."""
    tss: List[int] = []
    names: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed row in {path}: {line!r}")
            tss.append(_sec_to_ns(parts[0]))
            names.append(parts[1])
    if not tss:
        raise ValueError(f"No frames listed in {path}")
    arr = np.asarray(tss, dtype=np.int64)
    if not np.all(np.diff(arr) >= 0):
        raise ValueError(f"Frame timestamps in {path} are not sorted ascending.")
    return arr, names


def read_gt_tum(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a TUM ground-truth file into `(timestamps_ns, poses (N, 7))`."""
    tss: List[int] = []
    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) != 8:
                raise ValueError(f"Expected 8 TUM columns in {path}, got {len(parts)}")
            tss.append(_sec_to_ns(parts[0]))
            rows.append([float(v) for v in parts[1:]])
    if not tss:
        raise ValueError(f"No poses parsed from {path}")
    arr = np.asarray(tss, dtype=np.int64)
    if not np.all(np.diff(arr) >= 0):
        raise ValueError(f"Ground-truth timestamps in {path} are not sorted ascending.")
    return arr, np.asarray(rows, dtype=np.float64)


def to_relative_us(ts_ns: np.ndarray, offset_ns: int) -> np.ndarray:
    """Absolute ns to sequence-relative us, rounded. Used for frames, GT and events."""
    return ((ts_ns - offset_ns) + 500) // 1000


def _scan_unsynced_start(t_dset, chunk: int) -> int:
    """First usable event index of a stream whose clock starts unsynchronized.

    Skips the pre-lock prefix, finds the single backward step after the lock, and
    skips the re-covered span so no time interval is delivered twice. Reads in chunks.
    """
    n = len(t_dset)
    i_lock: "int | None" = None
    peak: "int | None" = None
    prev: "int | None" = None

    for base in range(0, n, chunk):
        t = np.asarray(t_dset[base : min(base + chunk, n)], dtype=np.int64)
        lo = base

        if i_lock is None:
            rel = int(np.searchsorted(t, _EPOCH_NS))
            if rel >= len(t):
                continue
            i_lock = lo + rel
            t, lo = t[rel:], lo + rel

        if peak is None:
            if prev is not None and t[0] < prev:
                peak, j = prev, 0
            else:
                back = np.flatnonzero(np.diff(t) < 0)
                if not back.size:
                    prev = int(t[-1])
                    continue
                peak, j = int(t[back[0]]), int(back[0]) + 1
            t, lo = t[j:], lo + j

        rel = int(np.searchsorted(t, peak, side="left"))
        if rel < len(t):
            return lo + rel
        prev = int(t[-1]) if len(t) else prev

    if i_lock is None:
        raise ValueError("Every event timestamp is before the clock lock.")
    if peak is not None:
        raise ValueError(
            "The event clock steps backwards and never recovers; the stream cannot be "
            "made monotonic by dropping a prefix."
        )
    return i_lock


def first_usable_event(path: Path, chunk: int = 1 << 22) -> Tuple[int, int, int]:
    """`(start_index, t_ns at it, n_total)` for `<cam_dir>/events.h5`.

    Clock repair for `vicon_aggressive_hdr`, whose DAVIS clock starts near 1970 and steps
    back once after locking: the prefix and the re-covered span are skipped.
    """
    with h5py.File(str(path), "r") as f:
        t = f["t"]
        n_total = len(t)
        if n_total == 0:
            raise ValueError(f"No events in {path}")
        t_start = int(f.attrs.get("t_start", t[0]))
        i0 = _scan_unsynced_start(t, chunk) if t_start < _EPOCH_NS else 0
        return i0, int(t[i0]), n_total


def _png_size(path: Path) -> "Tuple[int, int] | None":
    """`(w, h)` from a PNG's IHDR, or None if it is not a PNG we can read."""
    try:
        head = path.open("rb").read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != _PNG_MAGIC or head[12:16] != b"IHDR":
        return None
    w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    return w, h


def invalid_raw_frames(seq: Path, rig: Rig = MONO, out_dir: "Path | None" = None) -> List[str]:
    """Names in `images_undistorted/` whose raw frame is not 346x260 (or unreadable).

    Some bags contain truncated frames, which `cv2.remap` silently pads with black.
    """
    seq = Path(seq)
    out_dir = Path(out_dir) if out_dir else seq
    raw_dir = seq / rig.cam_dir / "images"
    bad: List[str] = []
    for p in sorted((out_dir / "images_undistorted").glob("*.png")):
        if _png_size(raw_dir / p.name) != (_EXPECTED_W, _EXPECTED_H):
            bad.append(p.name)
    return bad


def undistort_images(
    paths: List[Path],
    out_dir: Path,
    k_dist: np.ndarray,
    d: np.ndarray,
    k_new: np.ndarray,
    w: int,
    h: int,
    progress_every: int,
) -> None:
    """Remap every frame to the pinhole model, keeping its original basename."""
    out_dir.mkdir(parents=True, exist_ok=True)
    map_x, map_y = frame_maps(k_dist, d, k_new, w, h)
    for i, path in enumerate(paths):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        cv2.imwrite(str(out_dir / path.name), cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC))
        if progress_every and i % progress_every == 0:
            print(f"  undistorted {i}/{len(paths)} frames", flush=True)


def undistort_sequence(
    seq: Path,
    *,
    rig: Rig = MONO,
    out_dir: "Path | None" = None,
    alpha: float = 0.0,
    overwrite: bool = False,
    progress_every: int = 500,
) -> None:
    """Stage `undistort` for one extracted bag directory."""
    seq = Path(seq).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve() if out_dir else seq
    out_dir.mkdir(parents=True, exist_ok=True)

    davis = seq / rig.cam_dir
    manifest, events_h5 = davis / "images.txt", davis / "events.h5"
    gt_txt = seq / rig.gt_file
    for required in (davis / "images", manifest, events_h5, gt_txt):
        if not required.exists():
            raise FileNotFoundError(f"Missing required input: {required}")

    tss_imgs_ns, names = read_images_manifest(manifest)
    paths = [davis / n for n in names]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} frame(s) listed in {manifest} are not on disk, first: {missing[0]}"
        )
    h, w = cv2.imread(str(paths[0])).shape[:2]
    if (w, h) != (_EXPECTED_W, _EXPECTED_H):
        raise ValueError(f"Expected {_EXPECTED_W}x{_EXPECTED_H} DAVIS346 frames, got {w}x{h}")

    tss_gt_ns, gt_poses = read_gt_tum(gt_txt)
    ev_i0, ev_first_ns, n_events = first_usable_event(events_h5)
    print(
        f"Sequence : {seq.name}  ({len(paths)} frames, {w}x{h}, "
        f"{n_events / 1e6:.1f} Mev, {len(tss_gt_ns)} GT poses)"
    )
    if ev_i0:
        print(f"  repair : dropping the first {ev_i0} events (1970 prefix + backward step)")

    keep = tss_imgs_ns >= _EPOCH_NS
    if not keep.all():
        print(f"  repair : dropping {int((~keep).sum())} pre-lock frame(s)")
        tss_imgs_ns, paths = tss_imgs_ns[keep], [p for p, k in zip(paths, keep) if k]
    gt_keep = tss_gt_ns >= _EPOCH_NS
    if not gt_keep.all():
        print(f"  repair : dropping {int((~gt_keep).sum())} pre-lock GT pose(s)")
        tss_gt_ns, gt_poses = tss_gt_ns[gt_keep], gt_poses[gt_keep]

    offset_path = out_dir / "t_offset_us.txt"
    if offset_path.is_file() and not overwrite:
        offset_ns = int(np.loadtxt(str(offset_path)).astype(np.int64)) * 1000
        print(f"Offset   : {offset_ns // 1000} µs (reused; --overwrite to re-derive)")
    else:
        offset_ns = min(int(tss_imgs_ns[0]), int(tss_gt_ns[0]), ev_first_ns)
        if offset_ns < _EPOCH_NS:
            raise ValueError(f"Derived offset {offset_ns} ns is before the clock lock.")
        print(f"Offset   : {offset_ns // 1000} µs")

    tss_imgs_us = to_relative_us(tss_imgs_ns, offset_ns)
    np.savetxt(str(offset_path), np.array([offset_ns // 1000], dtype=np.int64), fmt="%d")
    np.savetxt(str(out_dir / "tss_imgs_us.txt"), tss_imgs_us, fmt="%d")
    np.savetxt(
        str(out_dir / "gt_stamped.txt"),
        np.column_stack([to_relative_us(tss_gt_ns, offset_ns).astype(np.float64), gt_poses]),
        fmt=["%d"] + ["%.9f"] * 7,
    )
    dt_ms = float(np.median(np.diff(tss_imgs_us))) / 1e3
    print(f"Frames   : {len(tss_imgs_us)} kept, median dt {dt_ms:.2f} ms ({1e3 / dt_ms:.1f} Hz)")

    k_dist, d = get_calib(rig)
    k_new, roi = new_camera_matrix(k_dist, d, w, h, alpha)
    # No trailing newline: some readers parse the whole file as one line.
    (out_dir / "calib_undist.txt").write_text(
        f"{k_new[0, 0]} {k_new[1, 1]} {k_new[0, 2]} {k_new[1, 2]}", encoding="utf-8"
    )
    print(
        f"Intrinsics: fx={k_new[0, 0]:.4f} fy={k_new[1, 1]:.4f} "
        f"cx={k_new[0, 2]:.4f} cy={k_new[1, 2]:.4f}  (alpha={alpha}, ROI {roi})"
    )

    write_rectify_map(out_dir / "rectify_map.h5", forward_map(k_dist, d, k_new, w, h))

    img_out = out_dir / "images_undistorted"
    n_existing = len(list(img_out.glob("*.png"))) if img_out.is_dir() else 0
    if n_existing == len(paths) and not overwrite:
        print(f"Frames   : images_undistorted/ already complete ({n_existing}) — skipping")
    else:
        print(f"Frames   : undistorting {len(paths)}…", flush=True)
        undistort_images(paths, img_out, k_dist, d, k_new, w, h, progress_every)

    print(f"Wrote    : {out_dir}/  →  next: --stage events_h5")
