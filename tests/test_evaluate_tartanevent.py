"""The TartanEvent driver plans packets like `scripts/evaluate.py`. CPU-only.

The synthetic prevoxelized sequence has frame value == voxel value == frame index.
"""

from __future__ import annotations

import argparse
import warnings

import h5py
import numpy as np
import pytest

from dapevo.config import DAPEVOConfig

H, W, N = 16, 16, 13
T = 1e6 / 30.0


@pytest.fixture(scope="module")
def et():
    from dapevo.evaluation import tartanevent

    return tartanevent


@pytest.fixture()
def prevox(tmp_path):
    import cv2

    seq = tmp_path / "scene" / "Easy" / "P000"
    (seq / "rgb").mkdir(parents=True)
    (seq / "voxels").mkdir()
    for i in range(N):
        cv2.imwrite(str(seq / "rgb" / f"{i:06d}_left.png"), np.full((H, W, 3), i, np.uint8))
        with h5py.File(seq / "voxels" / f"{i:06d}_left.h5", "w") as f:
            f["voxel"] = np.full((5, H, W), float(i), dtype=np.float32)
    np.savetxt(seq / "images_timestamps_us.txt", np.round(np.arange(N) * T), fmt="%d")
    return tmp_path


def _plan_args(**kw):
    a = argparse.Namespace(
        event_rate_mult=None, fill_missing_rgb=False, event_window=None, event_dt_ms=None
    )
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _load(et, root, stride=1, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return et._load_seq_data(
            "scene/Easy/P000", root, DAPEVOConfig(rgb_stride=stride), _plan_args(**kw)
        )


def _rgb(p):
    return None if p.rgb_frame is None else int(p.rgb_frame.flatten()[0])


def _vox(p):
    return int(p.event_voxel.flatten()[0])


def test_default_reads_every_frame_and_its_voxel(et, prevox):
    data = _load(et, prevox)
    assert [_rgb(p) for p in data.packets] == list(range(N))
    assert [_vox(p) for p in data.packets] == list(range(N))
    assert data.gt_rows.tolist() == list(range(N))


def test_stride_k_times_k_keeps_every_stored_voxel(et, prevox):
    data = _load(et, prevox, stride=3, event_rate_mult=3)
    assert [_rgb(p) for p in data.packets] == [i if i % 3 == 0 else None for i in range(N)]
    assert [_vox(p) for p in data.packets] == list(range(N))
    assert data.gt_rows.tolist() == list(range(N))


def test_stride_with_rgb_windows_reads_the_kept_frames_only(et, prevox):
    data = _load(et, prevox, stride=3, event_window="rgb")
    assert [_rgb(p) for p in data.packets] == [0, 3, 6, 9, 12]
    assert [_vox(p) for p in data.packets] == [0, 3, 6, 9, 12]
    assert data.gt_rows.tolist() == [0, 3, 6, 9, 12]


@pytest.mark.parametrize(
    "kw",
    [
        dict(stride=3),
        dict(stride=2, event_rate_mult=4),
        dict(stride=2, event_rate_mult=4, event_window="rgb"),
    ],
)
def test_other_packets_are_refused(et, prevox, kw):
    with pytest.raises(ValueError, match="prevoxelized voxels only"):
        _load(et, prevox, **kw)


def test_gt_rows_follow_the_poses_through_their_packets(et, prevox):
    data = _load(et, prevox, stride=3, event_rate_mult=3)
    stamps = np.array([data.packets[i].timestamp for i in (0, 4, 5, 12)])
    assert et._gt_rows_for(data, stamps).tolist() == [0, 4, 5, 12]
