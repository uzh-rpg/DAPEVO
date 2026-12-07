"""MVSEC preprocessing and event source: lens model, clock, GT clip, off-frame events.

Tests that need the release's `<family>_calib.zip` skip when it is absent.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from dapevo.preprocess.mvsec_undistort import (
    gt_clip,
    gt_to_tum,
    read_calib,
    sequence_name,
    to_relative_us,
    verify_published_maps,
)
from dapevo.stream.undistortion import forward_map

H, W = 260, 346


def _release_root() -> Path:
    """The published MVSEC HDF5 tree, from $MVSEC_HDF5_ROOT."""
    import os

    return Path(os.environ.get("MVSEC_HDF5_ROOT", "/nonexistent/MVSEC/hdf5"))


_RELEASE = _release_root()
_CALIB_ZIPS = sorted(_RELEASE.glob("*/*_calib.zip"))


def _needs_release():
    if not _CALIB_ZIPS:
        pytest.skip(f"MVSEC release not on this machine ({_RELEASE})")


# --- calibration ---


def test_rectification_matches_the_published_maps():
    """Our equidistant rectification matches the published maps, for every family."""
    _needs_release()
    for calib_zip in _CALIB_ZIPS:
        c = read_calib(calib_zip)
        assert c.D.shape == (4,)  # equidistant k1..k4
        err = verify_published_maps(
            calib_zip, forward_map(c.K, c.D, c.P, c.W, c.H, model="equidistant", r_rect=c.R)
        )
        assert err < 1e-3, f"{calib_zip.name}: {err} px"


def test_radtan_maps_are_rejected():
    """The same coefficients through the radtan path fail the map check."""
    _needs_release()
    import cv2

    calib_zip = _CALIB_ZIPS[0]
    c = read_calib(calib_zip)
    xs, ys = np.meshgrid(np.arange(c.W), np.arange(c.H))
    grid = np.stack((xs, ys), axis=-1).astype(np.float32).reshape(-1, 1, 2)
    radtan = np.asarray(
        cv2.undistortPoints(grid, c.K, c.D, R=c.R, P=c.P), dtype=np.float32
    ).reshape(c.H, c.W, 2)
    with pytest.raises(ValueError, match="published maps"):
        verify_published_maps(calib_zip, radtan)


def test_non_equidistant_calibration_raises(tmp_path):
    """A camchain that is not equidistant raises instead of being reinterpreted."""
    import yaml

    cam = {
        "cam0": {
            "distortion_model": "radtan",
            "intrinsics": [1.0, 1.0, 0.0, 0.0],
            "distortion_coeffs": [0.0] * 4,
            "rectification_matrix": np.eye(3).tolist(),
            "projection_matrix": np.eye(3, 4).tolist(),
            "resolution": [W, H],
        }
    }
    z = tmp_path / "fake_calib.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("camchain-imucam-fake.yaml", yaml.safe_dump(cam))
    with pytest.raises(ValueError, match="equidistant"):
        read_calib(z)


# --- the clock ---


def test_relative_us_is_exact_at_the_published_magnitude():
    """Microsecond digits survive conversion from float64 epoch seconds (~1.5e9 s)."""
    t_s = np.array([1504645177.449147, 1504645177.480955], dtype=np.float64)
    offset_us = 1504645177425000
    rel = to_relative_us(t_s, offset_us)
    assert rel.dtype == np.int64
    assert np.array_equal(rel, np.array([24147, 55955]))
    # The implied frame interval is the camera's, not a rounding artifact.
    assert int(np.diff(rel)[0]) == 31808


# --- the clip ---


def test_gt_clip_keeps_interior_dropouts():
    """The clip spans the GT window, so an interior GT dropout does not shorten the run."""
    tss = np.arange(0, 1000, 10, dtype=np.int64)  # 100 frames, 10 µs apart
    gt = np.concatenate([np.arange(105, 300, 5), np.arange(600, 905, 5)])  # 300 µs hole
    start, n = gt_clip(tss, gt)
    assert (start, n) == (11, 80)  # 110 µs .. 900 µs inclusive
    assert tss[start] >= gt.min() and tss[start + n - 1] <= gt.max()


def test_gt_clip_without_overlap_raises():
    with pytest.raises(ValueError, match="No frames inside"):
        gt_clip(np.arange(0, 100, 10), np.arange(500, 600, 5))


# --- ground truth ---


def test_rectifying_the_gt_rotates_without_moving_it():
    """Applying `R_rect` to the GT rotates the poses but leaves positions unchanged."""
    rng = np.random.default_rng(0)
    from scipy.spatial.transform import Rotation

    n = 16
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, :3, :3] = Rotation.random(n, random_state=1).as_matrix()
    poses[:, :3, 3] = rng.normal(size=(n, 3))
    R_rect = Rotation.from_rotvec([0.0, 0.0164, 0.0]).as_matrix()  # ~0.94 deg

    tum = gt_to_tum(poses, R_rect)
    assert np.array_equal(tum[:, :3], poses[:, :3, 3])
    back = Rotation.from_quat(tum[:, 3:]).as_matrix()
    assert np.allclose(back, poses[:, :3, :3] @ R_rect.T)
    # Identity R_rect leaves the rotations alone, too.
    assert np.allclose(
        Rotation.from_quat(gt_to_tum(poses, np.eye(3))[:, 3:]).as_matrix(), poses[:, :3, :3]
    )


def test_non_rotation_gt_raises():
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[1, :3, :3] *= 1.01  # a scaled "rotation"
    with pytest.raises(ValueError, match="orthonormal"):
        gt_to_tum(poses, np.eye(3))


# --- event clock ---


def test_backward_event_clock_is_refused(tmp_path):
    """An event clock that steps backwards raises."""
    import h5py

    from dapevo.preprocess.mvsec_undistort import probe_event_clock

    t = np.arange(10_000, dtype=np.float64) * 1e-4
    t[6000:] -= 0.5  # a 0.5 s step backwards
    with h5py.File(str(tmp_path / "ev.h5"), "w") as f:
        d = f.create_dataset(
            "e", data=np.column_stack([np.zeros_like(t), np.zeros_like(t), t, np.ones_like(t)])
        )
        with pytest.raises(ValueError, match="step backwards"):
            probe_event_clock(d)


def test_event_clock_probe_returns_the_span(tmp_path):
    import h5py

    from dapevo.preprocess.mvsec_undistort import probe_event_clock

    t = 1504645177.4 + np.arange(10_000) * 1e-4
    with h5py.File(str(tmp_path / "ev.h5"), "w") as f:
        d = f.create_dataset(
            "e", data=np.column_stack([np.zeros_like(t), np.zeros_like(t), t, np.ones_like(t)])
        )
        assert probe_event_clock(d) == (float(t[0]), float(t[-1]))


# --- event source ---


def _fake_release(
    path: Path, t_s: np.ndarray, xs: np.ndarray, ys: np.ndarray, ps: np.ndarray
) -> None:
    """A synthetic `<seq>_data.hdf5`: one (N, 4) float64 event block."""
    import h5py

    with h5py.File(str(path), "w") as f:
        f.create_dataset(
            "davis/left/events", data=np.column_stack([xs, ys, t_s, ps]).astype(np.float64)
        )


def _identity_map(path: Path) -> None:
    import h5py

    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    with h5py.File(str(path), "w") as f:
        f.create_dataset("rectify_map", data=np.stack((xs, ys), axis=-1).astype(np.float32))


def test_event_source_windows_on_the_sequence_clock(tmp_path):
    """Window bounds are sequence-relative µs while the file holds epoch seconds."""
    from dapevo.stream.event_source import MVSECEventSource

    offset_us = 1504645177425000
    t_s = offset_us * 1e-6 + np.arange(1000) * 1e-4  # 100 µs apart
    src_path, map_path = tmp_path / "seq_data.hdf5", tmp_path / "rectify_map.h5"
    _fake_release(
        src_path, t_s, np.full(1000, 10), np.full(1000, 20), np.where(np.arange(1000) % 2, 1, -1)
    )
    _identity_map(map_path)

    src = MVSECEventSource(src_path, map_path, offset_us)
    assert (src.H, src.W) == (H, W)
    whole = src.events_in_window(0, 100_000)
    assert whole.ts_us[0] == 0 and whole.ts_us[-1] == 99_900

    ev = src.events_in_window(10_000, 20_000)  # [100, 200) events
    assert len(ev.xs) == 100
    assert ev.ts_us[0] == 10_000 and ev.ts_us[-1] == 19_900
    assert set(np.unique(ev.ps)) <= {-1, 1}
    assert src.events_in_window(10_000, 10_000) is None  # empty window
    # A backwards query resets the monotone cursor.
    assert len(src.events_in_window(0, 10_000).xs) == 100
    src.close()


def test_event_source_drops_events_off_the_rectified_frame(tmp_path):
    """Events that rectify outside the frame are dropped, not clipped onto the border."""
    import h5py

    from dapevo.stream.event_source import MVSECEventSource

    offset_us = 0
    t_s = np.arange(100) * 1e-4
    src_path, map_path = tmp_path / "seq_data.hdf5", tmp_path / "rectify_map.h5"
    _fake_release(src_path, t_s, np.arange(100), np.full(100, 20), np.ones(100))
    _identity_map(map_path)
    with h5py.File(str(map_path), "r+") as f:  # send x < 50 off-frame
        rmap = f["rectify_map"][()]
        rmap[:, :50, 0] = -1.0
        f["rectify_map"][...] = rmap

    ev = MVSECEventSource(src_path, map_path, offset_us).events_in_window(0, 10_000)
    assert len(ev.xs) == 50
    assert ev.xs.min() == 50.0


# --- the spec ---


def test_out_name_strips_the_published_suffix():
    """The output directory is named for the sequence, not for the file it came from."""
    from dapevo.datasets.registry import load_preprocess_spec

    spec = load_preprocess_spec("mvsec")
    p = Path("/x/indoor_flying/indoor_flying1_data.hdf5")
    assert spec.out_name(p) == "indoor_flying1" == sequence_name(p)


def test_default_output_sits_next_to_the_family_folders():
    """Without --out_root, a sequence is written to <root>/<name>/, where evaluation finds it."""
    from dapevo.datasets.registry import load_preprocess_spec

    spec = load_preprocess_spec("mvsec")
    p = Path("/x/indoor_flying/indoor_flying1_data.hdf5")
    assert spec.default_out_dir(p) == Path("/x/indoor_flying1")
