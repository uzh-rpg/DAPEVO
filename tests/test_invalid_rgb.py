"""HKU's `--drop_invalid_rgb`: the named frames lose their RGB, whatever built the stream.

A fused stream keeps the packet as event-only; an RGB-only stream deletes it. CPU-only.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from dapevo.config import DAPEVOConfig
from dapevo.datasets.spec import SequenceInputs
from dapevo.stream import synchronizer
from dapevo.stream.event_source import RawEvents

H = W = 16
N = 8
DT = 40_000.0


class _FakeEventSource:
    """A few events in every window."""

    H, W = H, W

    def events_in_window(self, t0, t1):
        n = 4
        return RawEvents(
            xs=np.full(n, 4.0, dtype=np.float32),
            ys=np.full(n, 4.0, dtype=np.float32),
            ts_us=np.linspace(float(t0), float(t1), n),
            ps=np.ones(n, dtype=np.int8),
        )

    def close(self):
        pass


def _args(tmp_path, invalid=(), **over):
    import cv2

    rgb_dir = tmp_path / "images_undistorted"
    rgb_dir.mkdir(parents=True)
    for i in range(N):
        cv2.imwrite(str(rgb_dir / f"{i:05d}.png"), np.full((H, W, 3), i, dtype=np.uint8))
    tss = tmp_path / "tss_imgs_us.txt"
    np.savetxt(tss, 1e6 + np.arange(N) * DT, fmt="%.1f")
    a = argparse.Namespace(
        sequence=str(tmp_path),
        rgb_dir=str(rgb_dir),
        timestamps=str(tss),
        rgb_ext=".png",
        intrinsics=[10.0, 10.0, 8.0, 8.0],
        intrinsics_file=None,
        start_index=0,
        # What `run_single_sequence` turns `--max_packets 0` into.
        max_packets=sys.maxsize,
        stream_packets=False,
        event_rate_mult=None,
        event_dt_ms=None,
        inputs=SequenceInputs(
            event_source_factory=lambda _a: _FakeEventSource(),
            invalid_rgb_names={f"{i:05d}.png" for i in invalid},
        ),
    )
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _frame_of(p):
    """The frame index a packet's RGB came from (pixel value == index), else None."""
    return None if p.rgb_frame is None else int(p.rgb_frame.flatten()[0])


def test_synchronized_stream_keeps_the_packet_event_only(tmp_path):
    args = _args(tmp_path, invalid=[2, 5])
    pkts = synchronizer.build_packets(args, DAPEVOConfig(arch="dapevo"))
    assert len(pkts) == N, "a packet was deleted instead of going event-only"
    assert [_frame_of(p) for p in pkts] == [0, 1, None, 3, 4, None, 6, 7]
    assert all(p.event_voxel is not None for p in pkts)
    assert args.inputs.n_rgb_dropped_invalid == 2


def test_composes_with_rgb_stride(tmp_path):
    """Stride 2 keeps frame 2, which loses its RGB; frame 3 is not in the stream at all."""
    args = _args(tmp_path, invalid=[2, 3], event_rate_mult=2)
    pkts = synchronizer.build_packets(args, DAPEVOConfig(arch="dapevo", rgb_stride=2))
    assert [_frame_of(p) for p in pkts] == [0, None, None, None, 4, None, 6]
    assert args.inputs.n_rgb_dropped_invalid == 1


def test_composes_with_the_event_rate_multiplier(tmp_path):
    """Extra event-only packets do not shift which frame is dropped."""
    plain = synchronizer.build_packets(
        _args(tmp_path / "a", event_rate_mult=2), DAPEVOConfig(arch="dapevo")
    )
    args = _args(tmp_path / "b", invalid=[2], event_rate_mult=2)
    pkts = synchronizer.build_packets(args, DAPEVOConfig(arch="dapevo"))
    assert len(pkts) == len(plain) > N, "the upsampled stream changed length"
    assert [p.timestamp for p in pkts] == [p.timestamp for p in plain]
    kept = [f for f in (_frame_of(p) for p in pkts) if f is not None]
    assert kept == [0, 1, 3, 4, 5, 6, 7]
    assert args.inputs.n_rgb_dropped_invalid == 1


def test_rgb_only_stream_deletes_the_packet(tmp_path):
    args = _args(tmp_path, invalid=[2])
    pkts = synchronizer.build_packets(args, DAPEVOConfig(arch="dpvo"))
    assert [_frame_of(p) for p in pkts] == [0, 1, 3, 4, 5, 6, 7]
    assert args.inputs.n_rgb_dropped_invalid == 1


def test_streaming_counts_as_it_goes(tmp_path):
    args = _args(tmp_path, invalid=[1, 6], stream_packets=True)
    pkts = list(synchronizer.build_packets(args, DAPEVOConfig(arch="dpvo")))
    assert len(pkts) == N - 2 and args.inputs.n_rgb_dropped_invalid == 2


def test_no_names_leaves_the_stream_alone(tmp_path):
    args = _args(tmp_path)
    pkts = synchronizer.build_packets(args, DAPEVOConfig(arch="dapevo"))
    assert [_frame_of(p) for p in pkts] == list(range(N))
    assert args.inputs.n_rgb_dropped_invalid == 0
