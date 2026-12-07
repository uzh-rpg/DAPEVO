"""HKU-stereo uses its own `Rig` (camera dir, GT file, calibration), not HKU-mono's.

The shared code is covered by `test_hku_mono.py`.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from dapevo.preprocess.hku_events_h5 import convert_sequence
from dapevo.preprocess.hku_undistort import (
    MONO,
    STEREO_LEFT,
    get_calib,
    new_camera_matrix,
)
from dapevo.stream.event_source import write_rectify_map
from dapevo.stream.undistortion import forward_map

H, W = 260, 346


def test_the_two_rigs_are_distinct():
    """Different camera directory, different GT file, different lens."""
    assert (STEREO_LEFT.cam_dir, STEREO_LEFT.gt_file) != (MONO.cam_dir, MONO.gt_file)
    assert STEREO_LEFT.cam_dir == "davis_left"
    assert STEREO_LEFT.gt_file == "cpy_uav_viconros_odometry_tum.txt"

    k_s, d_s = get_calib(STEREO_LEFT)
    k_m, d_m = get_calib(MONO)
    assert not np.allclose(k_s, k_m) and not np.allclose(d_s, d_m)
    assert d_s.shape == (4,) and d_s[0] < 0  # k1 k2 p1 p2, barrel

    # Undistorted intrinsics, matching DEVO's published `calib_undist_left.txt` for this
    # rig. They are far from the mono rig's, so a rig mix-up fails here.
    k_new, roi = new_camera_matrix(k_s, d_s, W, H, 0.0)
    assert k_new[0, 0] == pytest.approx(200.82175742056637, abs=1e-9)
    assert k_new[1, 1] == pytest.approx(220.43605967484777, abs=1e-9)
    assert k_new[0, 2] == pytest.approx(176.9406317997558, abs=1e-9)
    assert k_new[1, 2] == pytest.approx(129.84157392589788, abs=1e-9)
    assert roi[2] >= W - 2 and roi[3] >= H - 2  # no black borders at alpha=0


def test_events_h5_reads_the_rigs_camera_dir(tmp_path):
    """`convert_sequence` follows the rig, and says which directory it wanted."""
    seq = tmp_path / "hku_synthetic"
    (seq / "davis_left").mkdir(parents=True)
    t_ns = 1666333971255393708 + np.arange(0, 2_000_000, 100, dtype=np.int64)
    rng = np.random.default_rng(0)
    with h5py.File(seq / "davis_left" / "events.h5", "w") as f:
        f.create_dataset("t", data=t_ns)
        f.create_dataset("x", data=rng.integers(0, W, t_ns.size, dtype=np.uint16))
        f.create_dataset("y", data=rng.integers(0, H, t_ns.size, dtype=np.uint16))
        f.create_dataset("p", data=rng.integers(0, 2, t_ns.size).astype(np.uint8))
        f.attrs["t_start"] = np.int64(t_ns[0])

    k, d = get_calib(STEREO_LEFT)
    k_new, _ = new_camera_matrix(k, d, W, H, 0.0)
    write_rectify_map(seq / "rectify_map.h5", forward_map(k, d, k_new, W, H))
    # Rounded, as `to_relative_us` rounds, so the first event lands on 0.
    np.savetxt(
        seq / "t_offset_us.txt", np.array([(t_ns[0] + 500) // 1000], dtype=np.int64), fmt="%d"
    )

    with pytest.raises(FileNotFoundError, match="davis346/events.h5"):
        convert_sequence(seq, rig=MONO)

    convert_sequence(seq, rig=STEREO_LEFT)
    with h5py.File(seq / "events_undistorted.h5", "r") as f:
        t = f["events/t"][()]
        assert f["events/x"].dtype == np.float32
        assert int(f.attrs["n_dropped_unsynced"]) == 0  # no 1970 prefix on these bags
    assert t[0] == 0 and np.all(np.diff(t) >= 0)


def test_hku_stereo_is_online_only_and_matches_its_layout():
    """No voxelize stage, and the layout names no voxel directory."""
    import yaml

    from dapevo.datasets.registry import load_preprocess_spec

    spec = load_preprocess_spec("hku_stereo")
    assert "voxelize" not in spec.stages
    assert spec.done_marker == "events_undistorted.h5"

    layout = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/datasets/hku_stereo.yaml").read_text()
    )
    assert "vox_dir" not in layout and "vox_ext" not in layout
    assert layout["rgb_dir"] == spec.image_dir
    assert layout["timestamps"] == spec.timestamps
    assert len(layout["sequences"]) == 9
