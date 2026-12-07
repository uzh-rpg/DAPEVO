"""`synchronizer.build_packets` on the fused architecture follows `plan_packets`. CPU-only.

Frames are read from disk (pixel value == frame index); events come from a fake source.
"""

from __future__ import annotations

import argparse
import sys
import types
import warnings

import h5py
import numpy as np
import pytest
import torch

from dapevo.datasets.spec import SequenceInputs
from dapevo.stream import synchronizer
from dapevo.stream.event_source import RawEvents
from dapevo.stream.packet_plan import plan_packets

T = 33_333.0  # camera period, µs
H = W = 16
NBINS = 5


class _FakeEventSource:
    """A few events in every window; records the windows it was asked for."""

    H, W = H, W

    def __init__(self):
        self.calls = []

    def events_in_window(self, t0, t1):
        self.calls.append((float(t0), float(t1)))
        n = 4
        return RawEvents(
            xs=np.full(n, 4.0, dtype=np.float32),
            ys=np.full(n, 4.0, dtype=np.float32),
            ts_us=np.linspace(float(t0), float(t1), n),
            ps=np.ones(n, dtype=np.int8),
        )

    def close(self):
        pass


def _uniform(n, t0=1_000_000.0):
    return t0 + T * np.arange(n, dtype=np.float64)


def _args(tmp_path, tss, **over):
    import cv2

    rgb_dir = tmp_path / "rgb"
    rgb_dir.mkdir(parents=True)
    for i in range(len(tss)):
        cv2.imwrite(str(rgb_dir / f"{i:05d}.png"), np.full((H, W, 3), i, dtype=np.uint8))
    tss_file = tmp_path / "tss_us.txt"
    np.savetxt(tss_file, np.asarray(tss), fmt="%.3f")
    src = _FakeEventSource()
    a = argparse.Namespace(
        sequence=str(tmp_path),
        rgb_dir=str(rgb_dir),
        timestamps=str(tss_file),
        rgb_ext=".png",
        intrinsics=[10.0, 10.0, 8.0, 8.0],
        intrinsics_file=None,
        start_index=0,
        max_packets=sys.maxsize,
        stream_packets=False,
        event_rate_mult=None,
        fill_missing_rgb=False,
        event_window=None,
        event_dt_ms=None,
        inputs=SequenceInputs(event_source_factory=lambda _a: src),
    )
    a._src = src
    for k, v in over.items():
        # Dataset-side values live on `inputs`, command-line ones on the namespace.
        setattr(a.inputs if k in SequenceInputs.__dataclass_fields__ else a, k, v)
    return a


def _cfg(**over):
    c = types.SimpleNamespace(arch="dapevo", event_voxel_bins=NBINS, rgb_stride=1, rgb_phase=0)
    for k, v in over.items():
        setattr(c, k, v)
    return c


def _frame_of(p):
    return None if p.rgb_frame is None else int(p.rgb_frame.flatten()[0])


def _build(args, cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return synchronizer.build_packets(args, cfg)


# --- the planned stream ---


def test_default_is_one_joint_packet_per_frame(tmp_path):
    tss = _uniform(8)
    pkts = _build(_args(tmp_path, tss), _cfg())
    assert [_frame_of(p) for p in pkts] == list(range(8))
    assert [p.timestamp for p in pkts] == pytest.approx(tss.tolist())
    assert all(p.event_voxel is not None and p.event_voxel.shape == (NBINS, H, W) for p in pkts)
    assert all(p.rgb_intrinsics is not None and p.event_intrinsics is not None for p in pkts)


@pytest.mark.parametrize("k,m", [(2, 2), (3, 3), (2, 4), (3, 1)])
def test_packets_follow_the_plan(tmp_path, k, m):
    tss = _uniform(13)
    args = _args(tmp_path, tss, event_rate_mult=m)
    pkts = _build(args, _cfg(rgb_stride=k))
    plan = plan_packets(tss, rgb_stride=k, event_rate_mult=m)
    assert [p.timestamp for p in pkts] == pytest.approx(plan.times_us.tolist())
    assert [_frame_of(p) for p in pkts] == [f if f >= 0 else None for f in plan.frame.tolist()]
    # One voxel per packet, over that packet's window. Compared as arrays:
    # pytest.approx does not accept a list of tuples.
    calls = np.array(args._src.calls)
    assert calls == pytest.approx(np.array([(w[1], w[2]) for w in plan.windows()]))
    assert np.array([(p.event_t_start, p.event_t_end) for p in pkts]) == pytest.approx(calls)


def test_stride_alone_warns_and_names_the_fix(tmp_path):
    with pytest.warns(UserWarning, match="--event_rate_mult 3"):
        synchronizer.build_packets(_args(tmp_path, _uniform(13)), _cfg(rgb_stride=3))


def test_stride_times_stride_does_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        synchronizer.build_packets(
            _args(tmp_path, _uniform(13), event_rate_mult=3), _cfg(rgb_stride=3)
        )


def test_training_window_warning(tmp_path):
    args = _args(tmp_path, _uniform(13), training_window_ms=T * 1e-3)
    with pytest.warns(UserWarning, match="trained on 33.3 ms"):
        synchronizer.build_packets(args, _cfg(rgb_stride=3))


def test_event_window_rgb_keeps_the_frame_interval(tmp_path):
    args = _args(tmp_path, _uniform(13), event_window="rgb")
    pkts = _build(args, _cfg(rgb_stride=3))
    assert len(pkts) == 5
    assert all(p.event_t_end - p.event_t_start == pytest.approx(T) for p in pkts)


def test_max_packets_and_start_index_clip_the_camera_frames(tmp_path):
    """The clip is in camera frames, before the plan: 6 frames from frame 2."""
    args = _args(tmp_path, _uniform(13), start_index=2, max_packets=6, event_rate_mult=2)
    pkts = _build(args, _cfg(rgb_stride=2))
    assert [_frame_of(p) for p in pkts] == [2, None, 4, None, 6]


def test_fill_missing_rgb(tmp_path):
    tss = np.delete(_uniform(10), [4])
    pkts = _build(_args(tmp_path, tss, fill_missing_rgb=True), _cfg())
    assert [_frame_of(p) for p in pkts] == [0, 1, 2, 3, None, 4, 5, 6, 7, 8]
    with pytest.raises(ValueError, match="rgb_stride 1"):
        _build(_args(tmp_path / "b", tss, fill_missing_rgb=True), _cfg(rgb_stride=2))


def test_streaming_gives_the_same_packets(tmp_path):
    a = _build(_args(tmp_path / "a", _uniform(9), event_rate_mult=2), _cfg(rgb_stride=2))
    b = list(
        _build(
            _args(tmp_path / "b", _uniform(9), event_rate_mult=2, stream_packets=True),
            _cfg(rgb_stride=2),
        )
    )
    assert [p.timestamp for p in a] == [p.timestamp for p in b]
    assert [_frame_of(p) for p in a] == [_frame_of(p) for p in b]
    # Streaming yields CPU tensors; the eager list is on the GPU when there is one.
    assert all(torch.equal(x.event_voxel.cpu(), y.event_voxel.cpu()) for x, y in zip(a, b))


# --- stored voxels ---


def _stored(tmp_path, tss):
    """One stored voxel per frame; voxel value == frame index."""
    vox_dir = tmp_path / "voxels"
    vox_dir.mkdir()
    for i in range(len(tss)):
        with h5py.File(vox_dir / f"{i:05d}.h5", "w") as f:
            f["voxel"] = np.full((NBINS, H, W), float(i), dtype=np.float32)
    stamps = tmp_path / "event_timestamps_us.txt"
    np.savetxt(stamps, np.asarray(tss), fmt="%.3f")
    return str(vox_dir), str(stamps)


def _voxel_of(p):
    return int(p.event_voxel.flatten()[0])


def test_stored_voxels_serve_the_default_and_k_times_k(tmp_path):
    tss = _uniform(10)
    for k in (1, 2):
        args = _args(tmp_path / f"s{k}", tss, event_rate_mult=k)
        args.inputs.vox_dir, args.inputs.vox_timestamps = _stored(tmp_path / f"s{k}", tss)
        pkts = _build(args, _cfg(rgb_stride=k))
        assert [_voxel_of(p) for p in pkts] == list(range(9 if k == 2 else 10))
        assert args._src.calls == [], "voxelized online although stored voxels fit"


def test_stored_voxels_serve_stride_with_rgb_windows(tmp_path):
    tss = _uniform(10)
    args = _args(tmp_path, tss, event_window="rgb")
    args.inputs.vox_dir, args.inputs.vox_timestamps = _stored(tmp_path, tss)
    pkts = _build(args, _cfg(rgb_stride=3))
    assert [_voxel_of(p) for p in pkts] == [0, 3, 6, 9]


def test_stored_voxels_refuse_windows_they_do_not_have(tmp_path):
    tss = _uniform(10)
    args = _args(tmp_path, tss)
    args.inputs.vox_dir, args.inputs.vox_timestamps = _stored(tmp_path, tss)
    with pytest.raises(ValueError, match="--voxelize_online"):
        _build(args, _cfg(rgb_stride=3))
