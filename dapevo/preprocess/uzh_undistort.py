"""Stage `undistort` for UZH-FPV (DAVIS): undistorted frames, rectification LUT and time base.

Adapted from DEVO's `scripts/pp_fpv.py`; output files match its formats. The lens is
fisheye (equidistant, k1..k4). Frames are remapped here; events keep raw coordinates and
are rectified at read time through `rectify_map.h5`. The earliest timestamp of frames,
events and GT is subtracted from all three. GT is moved from the IMU body to the camera frame.

Writes:

    calib_undist.txt                "fx fy cx cy", pinhole intrinsics after undistort
    rectify_map.h5                  (H, W, 2) float32, distorted pixel -> rectified (forward map)
    images_undistorted/             remapped frames, same basenames as img/
    images_timestamps_us.txt        one int per frame, us, offset-corrected
    t_offset_us.txt                 the offset, us
    stamped_groundtruth_us_cam.txt  GT in the camera frame, us timestamps
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from dapevo.stream.event_source import write_rectify_map
from dapevo.stream.undistortion import forward_map

_EXPECTED_W, _EXPECTED_H = 346, 260

# One calibration per sequence-name prefix, from DEVO's `get_calib_fpv` (Kalibr camchains):
# K = fx, fy, cx, cy (raw fisheye), D = equidistant k1..k4, T_cam_imu = camera-from-IMU.
_CALIB: dict[str, dict[str, List]] = {
    "indoor_45_": {
        "K": [173.07989681517137, 173.0734479068749, 163.31033691005516, 134.99889292308214],
        "D": [
            -0.03252275347038443,
            0.0010042799356776398,
            -0.0048537750326187136,
            0.0014604134198771906,
        ],
        "T_cam_imu": [
            [0.9999641031275889, 0.003197881415389814, -0.007846401129833277, 0.001265030971654739],
            [
                -0.003216308945288942,
                0.9999920967707336,
                -0.002337039332281246,
                -0.0025652081547025674,
            ],
            [
                0.007838865543278494,
                0.0023621918900207225,
                0.9999664855566258,
                -0.022231533861925983,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "indoor_forward_": {
        "K": [172.98992850734132, 172.98303181090185, 163.33639726024606, 134.99537889030861],
        "D": [
            -0.027576733308582076,
            -0.006593578674675004,
            0.0008566938165177085,
            -0.00030899587045247486,
        ],
        "T_cam_imu": [
            [
                0.9999711474430529,
                0.0013817010649267755,
                -0.007469617365767657,
                0.00018050225881571712,
            ],
            [
                -0.0014085305353606873,
                0.9999925720306121,
                -0.00358774655345255,
                -0.004316353415695194,
            ],
            [
                0.007464604688444933,
                0.0035981642219379494,
                0.9999656658561218,
                -0.027547385763471585,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "outdoor_forward_": {
        "K": [174.23979032083346, 174.11105443010973, 163.91078563399876, 140.9726709818771],
        "D": [
            -0.03560363132286886,
            0.001974723646350411,
            -0.0045671620060236855,
            0.0011707729112974909,
        ],
        "T_cam_imu": [
            [
                0.9998829655327196,
                0.005335413966337045,
                -0.014338360969823338,
                -0.0015224098391112568,
            ],
            [
                -0.005432624310654592,
                0.9999624656424586,
                -0.006749362884958196,
                -0.006621897399791399,
            ],
            [0.014301812143655866, 0.00682646790524808, 0.9998744208676132, -0.023154837302635834],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "outdoor_45_": {
        "K": [171.3189331749973, 171.16692506281044, 163.16606072570642, 134.5434626825864],
        "D": [
            -0.029972792860434635,
            0.0006320907049280105,
            -0.0031606524316315924,
            0.0002443885128981053,
        ],
        "T_cam_imu": [
            [
                0.9999981428301098,
                0.0019147782261195044,
                0.00021899926037192538,
                0.001766255281872623,
            ],
            [
                -0.0019146079880968678,
                0.9999978668768189,
                -0.00077493100586091,
                -0.0026482043960448266,
            ],
            [
                -0.00022048261423629378,
                0.0007745102689490837,
                0.9999996757605775,
                -0.0277503831648819,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
}


def get_calib(seq_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(K 3x3, D 4, T_cam_imu 4x4)` for a sequence, matched by basename prefix."""
    for prefix, entry in _CALIB.items():
        if seq_name.startswith(prefix):
            fx, fy, cx, cy = entry["K"]
            k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            return (
                k,
                np.asarray(entry["D"], dtype=np.float64),
                np.asarray(entry["T_cam_imu"], dtype=np.float64),
            )
    raise ValueError(
        f"No UZH-FPV calibration group matches {seq_name!r}. "
        f"Expected a name starting with one of {sorted(_CALIB)}."
    )


# Timestamps
def read_manifest_tss_us(path: Path, idx: int = 1) -> np.ndarray:
    """Timestamps in us from an `# id timestamp name` manifest (seconds); must be sorted."""
    tss_s: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            tss_s.append(float(line.split()[idx]))
    if not tss_s:
        raise ValueError(f"No timestamps parsed from {path}")
    tss_us = 1e6 * np.asarray(tss_s, dtype=np.float64)
    if not np.all(np.diff(tss_us) >= 0):
        raise ValueError(f"Timestamps in {path} are not sorted ascending.")
    return tss_us


def min_event_ts_us(path: Path, chunk_rows: int = 4_000_000) -> float:
    """Earliest event timestamp in us, streaming the first column of `events.txt` in chunks.

    Keep `float_precision="round_trip"`: the default parser can be off by one ULP.
    """
    import pandas as pd

    best = np.inf
    reader = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=[0],
        dtype=np.float64,
        float_precision="round_trip",
        chunksize=chunk_rows,
    )
    n = 0
    for chunk in reader:
        col = chunk.iloc[:, 0].to_numpy()
        if col.size:
            best = min(best, float(col.min()))
        n += col.size
    if not np.isfinite(best):
        raise ValueError(f"No events parsed from {path}")
    print(f"  scanned {n:,} events, first at {best:.6f} s")
    return best * 1e6


def compute_offset_us(tss_imgs_us: np.ndarray, tss_gt_us: np.ndarray, events_min_us: float) -> int:
    """Common time offset in us: the earliest timestamp across frames, GT and events."""
    offset = np.minimum(events_min_us, np.minimum(tss_gt_us.min(), tss_imgs_us.min()))
    offset_us = int(np.int64(offset))
    if offset_us <= 0:
        raise ValueError(f"Nonsensical time offset {offset_us} — are the timestamps epoch seconds?")
    return offset_us


# Ground truth
def _check_rot(rot: np.ndarray, eps: float = 1e-6) -> None:
    """Raise if a GT rotation is not a proper right-handed rotation."""
    if not np.allclose(rot.T @ rot, np.eye(3), atol=eps):
        raise ValueError("Ground-truth rotation is not orthonormal.")
    if abs(np.linalg.det(rot) - 1.0) > 1e-3:
        raise ValueError("Ground-truth rotation has determinant != 1.")
    if abs(float(np.dot(np.cross(rot[:, 0], rot[:, 1]), rot[:, 2])) - 1.0) > 1e-3:
        raise ValueError("Ground-truth rotation is not right-handed.")


def gt_to_camera_frame(gt_us: np.ndarray, t_cam_imu: np.ndarray) -> np.ndarray:
    """Map IMU-body GT rows `[t_us, tx,ty,tz, qx,qy,qz,qw]` to the camera frame.

    `T_world_cam = T_world_body @ inv(T_cam_imu)`.
    """
    from scipy.spatial.transform import Rotation

    t_body_cam = np.linalg.inv(t_cam_imu)
    out = np.empty_like(gt_us)
    out[:, 0] = gt_us[:, 0]
    for i, row in enumerate(gt_us[:, 1:]):
        t_world_body = np.eye(4)
        t_world_body[:3, 3] = row[:3]
        t_world_body[:3, :3] = Rotation.from_quat(row[3:]).as_matrix()
        _check_rot(t_world_body[:3, :3])
        t_world_cam = t_world_body @ t_body_cam
        out[i, 1:4] = t_world_cam[:3, 3]
        out[i, 4:] = Rotation.from_matrix(t_world_cam[:3, :3]).as_quat()
    return out


# Undistortion
def image_paths(img_dir: Path) -> List[Path]:
    """Every `.png` in `img/`, sorted by name."""
    paths = sorted(p for p in img_dir.iterdir() if p.suffix == ".png")
    if not paths:
        raise FileNotFoundError(f"No .png frames in {img_dir}")
    return paths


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
    """Undistort every fisheye frame to the pinhole model, written as 3-channel BGR as in DEVO."""
    out_dir.mkdir(parents=True, exist_ok=True)
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
        k_dist, d, np.eye(3), k_new, (w, h), cv2.CV_32FC1
    )
    for i, path in enumerate(paths):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        cv2.imwrite(str(out_dir / path.name), cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC))
        if progress_every and i % progress_every == 0:
            print(f"  undistorted {i}/{len(paths)} frames", flush=True)


def undistort_sequence(
    seq: Path, *, out_dir: "Path | None" = None, overwrite: bool = False, progress_every: int = 500
) -> None:
    """Stage `undistort` for one sequence, writing into `out_dir` (default: in place)."""
    seq = Path(seq).expanduser().resolve()
    if not seq.is_dir():
        raise NotADirectoryError(f"Sequence dir not found: {seq}")
    out_dir = Path(out_dir).expanduser().resolve() if out_dir else seq
    out_dir.mkdir(parents=True, exist_ok=True)

    events_txt = seq / "events.txt"
    gt_txt = seq / "groundtruth.txt"
    has_gt = gt_txt.is_file()
    for required in (seq / "img", seq / "images.txt", events_txt):
        if not required.exists():
            raise FileNotFoundError(f"Missing required input: {required}")

    paths = image_paths(seq / "img")
    h, w = cv2.imread(str(paths[0])).shape[:2]
    if (w, h) != (_EXPECTED_W, _EXPECTED_H):
        raise ValueError(f"Expected {_EXPECTED_W}x{_EXPECTED_H} DAVIS frames, got {w}x{h}")

    k_dist, d, t_cam_imu = get_calib(seq.name)
    print(f"Sequence : {seq.name}  ({len(paths)} frames, {w}x{h}, GT: {'yes' if has_gt else 'no'})")

    # Time base
    tss_imgs_us = read_manifest_tss_us(seq / "images.txt", idx=1)
    if len(tss_imgs_us) != len(paths):
        raise ValueError(
            f"images.txt lists {len(tss_imgs_us)} frames but img/ holds {len(paths)} .png files."
        )
    gt_us = np.loadtxt(str(gt_txt), skiprows=1) if has_gt else None
    if gt_us is not None:
        gt_us = np.atleast_2d(gt_us).astype(np.float64)
        gt_us[:, 0] *= 1e6

    offset_path = out_dir / "t_offset_us.txt"
    if offset_path.is_file() and not overwrite:
        offset_us = int(np.loadtxt(str(offset_path)).astype(np.int64))
        print(f"Offset   : {offset_us} µs (reused from t_offset_us.txt; --overwrite to re-derive)")
    else:
        print("Offset   : scanning events.txt for the earliest timestamp…", flush=True)
        tss_gt_us = gt_us[:, 0] if gt_us is not None else tss_imgs_us
        offset_us = compute_offset_us(tss_imgs_us, tss_gt_us, min_event_ts_us(events_txt))
        print(f"Offset   : {offset_us} µs")

    tss_imgs_us = tss_imgs_us - offset_us
    if gt_us is not None:
        gt_us[:, 0] -= offset_us

    # Output formats match DEVO's.
    np.savetxt(str(offset_path), np.array([offset_us]))
    np.savetxt(str(out_dir / "images_timestamps_us.txt"), tss_imgs_us, fmt="%d")
    if gt_us is not None:
        np.savetxt(
            str(out_dir / "stamped_groundtruth_us_cam.txt"),
            gt_to_camera_frame(gt_us, t_cam_imu),
            fmt="%.6f",
        )

    # Undistortion. balance=0 crops to the valid region, so no black borders.
    k_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        k_dist, d, (w, h), np.eye(3), balance=0
    )
    # No trailing newline, matching DEVO.
    (out_dir / "calib_undist.txt").write_text(
        f"{k_new[0, 0]} {k_new[1, 1]} {k_new[0, 2]} {k_new[1, 2]}", encoding="utf-8"
    )
    print(
        f"Intrinsics: fx={k_new[0, 0]:.4f} fy={k_new[1, 1]:.4f} "
        f"cx={k_new[0, 2]:.4f} cy={k_new[1, 2]:.4f}"
    )

    write_rectify_map(
        out_dir / "rectify_map.h5", forward_map(k_dist, d, k_new, w, h, model="equidistant")
    )

    img_out = out_dir / "images_undistorted"
    n_existing = len(list(img_out.glob("*.png"))) if img_out.is_dir() else 0
    if n_existing == len(paths) and not overwrite:
        print(
            f"Frames   : images_undistorted/ already complete ({n_existing}) — skipping "
            f"(--overwrite to redo)"
        )
    else:
        print(f"Frames   : undistorting {len(paths)}…", flush=True)
        undistort_images(paths, img_out, k_dist, d, k_new, w, h, progress_every)

    print(f"Wrote    : {out_dir}/  →  next: --stage events_h5")
