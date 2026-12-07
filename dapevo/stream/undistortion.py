"""Undistortion to a pinhole camera, for frames and events.

Two lens models, with Kalibr's names: `radtan` (`k1 k2 p1 p2`) and `equidistant`
(fisheye, `k1 k2 k3 k4`). Nothing checks which one the four coefficients belong to: the
wrong model silently warps every frame. Frames are resampled through the inverse map
(pinhole -> raw), events looked up in the forward map (raw -> pinhole).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

LENS_MODELS = ("radtan", "equidistant")


def read_calib(path: "str | Path") -> Tuple[np.ndarray, np.ndarray]:
    """`fx fy cx cy [d1 d2 d3 d4]` -> `(K 3x3, D 4)`; D is zeros without distortion."""
    v = np.loadtxt(str(path), dtype=np.float64).reshape(-1)
    if v.size not in (4, 8):
        raise ValueError(
            f"{path}: expected 4 or 8 values (fx fy cx cy [d1 d2 d3 d4]), got {v.size}"
        )
    fx, fy, cx, cy = v[:4]
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return k, (v[4:] if v.size == 8 else np.zeros(4))


def new_camera_matrix(
    k_dist: np.ndarray, d: np.ndarray, w: int, h: int, alpha: float
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Pinhole `K` for the undistorted image, plus the all-valid ROI OpenCV reports."""
    k_new, roi = cv2.getOptimalNewCameraMatrix(k_dist, d, (w, h), alpha, (w, h))
    return np.asarray(k_new, dtype=np.float64), tuple(int(v) for v in roi)


def cropped_camera_matrix(
    k_dist: np.ndarray, d: np.ndarray, w: int, h: int, model: str = "radtan"
) -> np.ndarray:
    """Pinhole `K` whose undistorted image holds only valid pixels (no black borders)."""
    if model == "equidistant":
        return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            k_dist, d, (w, h), np.eye(3), balance=0
        )
    return new_camera_matrix(k_dist, d, w, h, 0.0)[0]


def frame_maps(
    k_dist: np.ndarray, d: np.ndarray, k_new: np.ndarray, w: int, h: int, model: str = "radtan"
) -> Tuple[np.ndarray, np.ndarray]:
    """`(map_x, map_y)` for `cv2.remap`: the inverse map, pinhole pixel -> raw pixel."""
    init = (
        cv2.fisheye.initUndistortRectifyMap
        if model == "equidistant"
        else cv2.initUndistortRectifyMap
    )
    return init(k_dist, d, np.eye(3), k_new, (w, h), cv2.CV_32FC1)


def forward_map(
    k_dist: np.ndarray,
    d: np.ndarray,
    k_new: np.ndarray,
    w: int,
    h: int,
    model: str = "radtan",
    r_rect: "np.ndarray | None" = None,
) -> np.ndarray:
    """`(H, W, 2)` float32 LUT `rmap[y, x] = (x', y')`, raw pixel -> pinhole pixel.

    `r_rect` is a stereo rectification rotation (MVSEC); identity without one.
    """
    r = np.eye(3) if r_rect is None else r_rect
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    xys = np.stack((xs, ys), axis=-1).astype(np.float32)
    if model == "equidistant":
        rect = cv2.fisheye.undistortPoints(xys, k_dist, d, R=r, P=k_new)
    else:
        # The radtan `undistortPoints` silently misreads an (H, W, 2) grid; pass (N, 1, 2).
        rect = cv2.undistortPoints(xys.reshape(-1, 1, 2), k_dist, d, R=r, P=k_new)
    return np.asarray(rect, dtype=np.float32).reshape(h, w, 2)
