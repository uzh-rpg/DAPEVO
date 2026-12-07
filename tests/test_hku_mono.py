"""HKU-mono preprocessing: the radtan lens model, the forward rectify map, the
`vicon_aggressive_hdr` clock repair, and stage resolution.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest

from dapevo.preprocess.hku_events_h5 import convert_sequence
from dapevo.preprocess.hku_undistort import (
    _sec_to_ns,
    first_usable_event,
    get_calib,
    new_camera_matrix,
    to_relative_us,
)
from dapevo.stream.event_source import write_rectify_map
from dapevo.stream.undistortion import forward_map

H, W = 260, 346
# The first frame of vicon_hdr1, to the nanosecond.
EPOCH = 1641270591132717053


def _write_source(path: Path, t_ns: np.ndarray) -> None:
    """A synthetic davis346/events.h5 in the layout the bag extraction writes."""
    rng = np.random.default_rng(0)
    n = t_ns.size
    with h5py.File(str(path), "w") as f:
        f.create_dataset("t", data=t_ns.astype(np.int64))
        f.create_dataset("x", data=rng.integers(0, W, n, dtype=np.uint16))
        f.create_dataset("y", data=rng.integers(0, H, n, dtype=np.uint16))
        f.create_dataset("p", data=rng.integers(0, 2, n).astype(np.uint8))
        f.attrs["height"], f.attrs["width"] = np.int64(H), np.int64(W)
        f.attrs["t_start"], f.attrs["t_end"] = np.int64(t_ns[0]), np.int64(t_ns[-1])
        f.attrs["num_events"] = np.int64(n)


def _stage1_outputs(seq: Path, offset_ns: int) -> None:
    seq.mkdir(parents=True, exist_ok=True)
    k, d = get_calib()
    k_new, _ = new_camera_matrix(k, d, W, H, 0.0)
    write_rectify_map(seq / "rectify_map.h5", forward_map(k, d, k_new, W, H))
    np.savetxt(seq / "t_offset_us.txt", np.array([offset_ns // 1000], dtype=np.int64), fmt="%d")


def test_timestamps_are_exact():
    """9 published decimals survive; `float` would quantize them to ~0.24 µs."""
    assert _sec_to_ns("1641270591.142777205") == 1641270591142777205
    assert int(float("1641270591.142777205") * 1e9) != 1641270591142777205
    t = np.array([1641270591142777205, 1641270591186118126], dtype=np.int64)
    assert np.array_equal(to_relative_us(t, EPOCH), np.array([10060, 53401]))


def test_calibration_is_radtan_not_fisheye():
    """The DAVIS346 is radtan: `alpha=0` gives an anisotropy the fisheye model cannot."""
    k, d = get_calib()
    assert d.shape == (4,) and d[0] < 0  # k1 k2 p1 p2, barrel
    k_new, roi = new_camera_matrix(k, d, W, H, 0.0)
    assert k_new[0, 0] == pytest.approx(210.6414, abs=1e-3)
    assert k_new[1, 1] == pytest.approx(232.6736, abs=1e-3)
    # Raw fx == fy to 0.1%; undistorting to the all-valid rect breaks that.
    assert abs(k_new[0, 0] - k_new[1, 1]) > 15.0
    assert roi[2] >= W - 2 and roi[3] >= H - 2  # no black borders at alpha=0


def test_rectify_map_is_the_forward_map(tmp_path):
    """`rectify_map.h5` is the forward map: raw -> LUT -> inverse map is ~identity."""
    k, d = get_calib()
    k_new, _ = new_camera_matrix(k, d, W, H, 0.0)
    write_rectify_map(tmp_path / "rectify_map.h5", forward_map(k, d, k_new, W, H))
    with h5py.File(tmp_path / "rectify_map.h5", "r") as f:
        rmap = f["rectify_map"][()]
    assert rmap.shape == (H, W, 2)

    mx, my = cv2.initUndistortRectifyMap(k, d, np.eye(3), k_new, (W, H), cv2.CV_32FC1)
    ys, xs = np.mgrid[0:H, 0:W]
    xr, yr = rmap[..., 0], rmap[..., 1]
    inside = (xr >= 0) & (xr < W - 1) & (yr >= 0) & (yr < H - 1)
    xi, yi = np.round(xr[inside]).astype(int), np.round(yr[inside]).astype(int)
    err = np.hypot(mx[yi, xi] - xs[inside], my[yi, xi] - ys[inside])
    # Sub-pixel: the residual is the integer rounding above, not the map.
    assert np.median(err) < 0.5 and err.max() < 1.5
    assert inside.mean() > 0.9


def test_unsynced_prefix_and_backward_step(tmp_path):
    """An unsynced prefix then one backward step (vicon_aggressive_hdr's clock) is repaired."""
    pre = np.arange(0, 240_000_000, 1_000, dtype=np.int64)
    a = EPOCH + np.arange(0, 1_000_000, 1_000, dtype=np.int64)
    peak = int(a[-1])
    b = peak - 390_000_000 + np.arange(0, 500_000_000, 1_000, dtype=np.int64)
    t_ns = np.concatenate([pre, a, b])

    seq = tmp_path / "vicon_synthetic"
    (seq / "davis346").mkdir(parents=True)
    _write_source(seq / "davis346" / "events.h5", t_ns)

    i0, first_ns, n_total = first_usable_event(seq / "davis346" / "events.h5", 4096)
    assert n_total == t_ns.size
    assert first_ns >= peak
    assert t_ns[i0 - 1] < peak <= t_ns[i0]
    assert i0 == pre.size + a.size + int(np.searchsorted(b, peak))

    _stage1_outputs(seq, first_ns)
    convert_sequence(seq)
    with h5py.File(seq / "events_undistorted.h5", "r") as f:
        t = f["events/t"][()]
        assert f.attrs["n_dropped_unsynced"] == i0
        assert f["events/x"].dtype == np.float32
        assert f["events/t"].chunks is None and f["events/t"].compression is None
    assert t[0] == 0 and np.all(np.diff(t) >= 0)


def test_second_backward_step_raises(tmp_path):
    """A second backward step raises instead of being patched over."""
    t_ns = EPOCH + np.arange(0, 1_000_000, 100, dtype=np.int64)
    t_ns[5000] = t_ns[4000]
    seq = tmp_path / "vicon_broken"
    (seq / "davis346").mkdir(parents=True)
    _write_source(seq / "davis346" / "events.h5", t_ns)
    _stage1_outputs(seq, int(t_ns[0]))
    with pytest.raises(ValueError, match="not non-decreasing"):
        convert_sequence(seq)
    assert not (seq / "events_undistorted.h5").exists()


def test_out_of_frame_events_are_dropped(tmp_path):
    """Events rectified outside the frame are dropped, not clamped onto the border."""
    t_ns = EPOCH + np.arange(0, 2_000_000, 100, dtype=np.int64)
    seq = tmp_path / "vicon_oof"
    (seq / "davis346").mkdir(parents=True)
    _write_source(seq / "davis346" / "events.h5", t_ns)
    _stage1_outputs(seq, int(t_ns[0]))
    convert_sequence(seq)
    with h5py.File(seq / "events_undistorted.h5", "r") as f:
        x, y = f["events/x"][()], f["events/y"][()]
        n_drop = int(f.attrs["n_dropped_out_of_frame"])
    assert n_drop > 0, "a full-sensor spread must lose the barrel periphery at alpha=0"
    assert x.min() >= 0 and x.max() <= W - 1
    assert y.min() >= 0 and y.max() <= H - 1


def test_declared_stages_have_implementations():
    """Every declared preprocessing stage resolves, in `stage_impls` or the shared table."""
    from dapevo.datasets.registry import DATASETS, load_preprocess_spec
    from dapevo.preprocess.stages import STAGES

    seen = 0
    for name in DATASETS:
        try:
            spec = load_preprocess_spec(name)
        except SystemExit:
            continue  # dataset with no preprocessing
        for stage in spec.stages:
            assert stage in spec.stage_impls or stage in STAGES, (
                f"{name}: stage {stage!r} has no implementation"
            )
        seen += 1
    assert seen > 0


def test_hku_mono_is_online_only():
    """No voxelize stage, and the layout names no voxel directory."""
    import yaml

    from dapevo.datasets.registry import load_preprocess_spec

    spec = load_preprocess_spec("hku_mono")
    assert "voxelize" not in spec.stages
    assert spec.done_marker == "events_undistorted.h5"

    layout = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/datasets/hku_mono.yaml").read_text()
    )
    assert "vox_dir" not in layout and "vox_ext" not in layout
    assert layout["rgb_dir"] == spec.image_dir
    assert layout["timestamps"] == spec.timestamps
    assert len(layout["sequences"]) == 11
