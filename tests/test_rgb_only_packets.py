"""The RGB-only packet stream `synchronizer.build_packets` builds for `arch: dpvo`.

It needs no event source or event file, and its voxel slot is None. CPU-only.
"""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from dapevo.config import DAPEVOConfig, arch_has_events
from dapevo.datasets.spec import SequenceInputs
from dapevo.stream import synchronizer

H = W = 16


def _sequence(tmp_path, n: int = 6):
    """A minimal on-disk sequence: PNG frames + a timestamps file, and no events."""
    import cv2

    rgb_dir = tmp_path / "images_undistorted"
    rgb_dir.mkdir()
    for i in range(n):
        cv2.imwrite(str(rgb_dir / f"{i:05d}.png"), np.full((H, W, 3), i, dtype=np.uint8))
    tss = tmp_path / "tss_imgs_us.txt"
    np.savetxt(tss, np.arange(n, dtype=np.float64) * 40_000.0, fmt="%.1f")
    return rgb_dir, tss


def _args(tmp_path, n: int = 6, **over):
    rgb_dir, tss = _sequence(tmp_path, n)
    a = argparse.Namespace(
        sequence=str(tmp_path),
        rgb_dir=str(rgb_dir),
        timestamps=str(tss),
        rgb_ext=".png",
        intrinsics=[10.0, 10.0, 8.0, 8.0],
        intrinsics_file=None,
        start_index=0,
        max_packets=0,
        stream_packets=False,
        event_rate_mult=None,
        event_dt_ms=None,
        inputs=SequenceInputs(),
    )
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _cfg(**over):
    return DAPEVOConfig(arch="dpvo", event_voxel_bins=5, **over)


def test_needs_no_event_source(tmp_path):
    """The stream builds with no `event_source_factory` in its inputs."""
    pkts = synchronizer.build_packets(_args(tmp_path), _cfg())
    assert len(pkts) == 6
    assert all(p.event_voxel is None for p in pkts)
    assert all(p.rgb_frame is not None for p in pkts)


def test_needs_no_event_file_on_disk(tmp_path):
    """The sequence dir holds frames and nothing else; the stream still builds."""
    args = _args(tmp_path)
    assert not list((tmp_path).glob("*.h5"))
    pkts = synchronizer.build_packets(args, _cfg())
    assert [p.keyframe_id for p in pkts] == list(range(6))
    assert [p.timestamp for p in pkts] == [0.0, 40e3, 80e3, 120e3, 160e3, 200e3]


def test_voxel_slot_is_none_not_zeros(tmp_path):
    """The voxel slot is None: a zero grid would look like an empty event window."""
    pkts = synchronizer.build_packets(_args(tmp_path), _cfg())
    for p in pkts:
        assert p.event_voxel is None
        assert p.event_t_start is None and p.event_t_end is None
        # Still carried: `runner.run_once` passes these to the tracker every packet.
        assert p.rgb_intrinsics is not None and p.event_intrinsics is not None


def test_max_packets_clips(tmp_path):
    pkts = synchronizer.build_packets(_args(tmp_path, max_packets=3), _cfg())
    assert len(pkts) == 3


def test_event_rate_mult_raises(tmp_path):
    """`--event_rate_mult` raises: the added packets would carry nothing."""
    with pytest.raises(ValueError, match="no event branch"):
        synchronizer.build_packets(_args(tmp_path, event_rate_mult=4), _cfg())


def test_rgb_stride_skips_frames(tmp_path):
    """`rgb_stride` drops frames, so the RGB-only baseline runs at a lower frame rate."""
    pkts = synchronizer.build_packets(_args(tmp_path), _cfg(rgb_stride=2))
    assert [p.timestamp for p in pkts] == [0.0, 80e3, 160e3]
    assert all(p.rgb_frame is not None for p in pkts)


def test_fill_missing_rgb_raises(tmp_path):
    """Filling adds event-only packets, which an RGB-only arch cannot track."""
    with pytest.raises(ValueError, match="no event branch"):
        synchronizer.build_packets(_args(tmp_path, fill_missing_rgb=True), _cfg())


def test_streaming_path_matches(tmp_path):
    pkts = list(synchronizer.build_packets(_args(tmp_path, stream_packets=True), _cfg()))
    assert len(pkts) == 6 and all(p.event_voxel is None for p in pkts)


class _FakeEventSource:
    """Enough of an event reader for `iter_voxels_online`: one event per window."""

    def __init__(self):
        self.H, self.W = H, W
        self.calls = []

    def events_in_window(self, t0, t1):
        from dapevo.stream.event_source import RawEvents

        self.calls.append((float(t0), float(t1)))
        n = 4
        return RawEvents(
            xs=np.full(n, 4.0, dtype=np.float32),
            ys=np.full(n, 4.0, dtype=np.float32),
            ts_us=np.linspace(float(t0), float(t1), n, dtype=np.float64),
            ps=np.ones(n, dtype=np.int8),
        )

    def close(self):
        pass


def test_fused_arch_still_takes_the_event_path(tmp_path):
    """`arch: dapevo` still needs an event source, rather than silently running RGB-only."""
    with pytest.raises(ValueError, match="event_source_factory"):
        synchronizer.build_packets(_args(tmp_path), DAPEVOConfig(arch="dapevo"))


def test_arch_has_events_covers_the_default():
    """`arch=None` (not overridden on the CLI) means the dataclass default, which has events."""
    assert arch_has_events(None) is arch_has_events(DAPEVOConfig.arch) is True
    assert arch_has_events("dpvo") is False


def test_no_vox_tag_and_no_voxelization_row():
    """An RGB-only run gets no vox tag and a config row that says `rgb_only`."""
    from dapevo.evaluation.output_layout import (
        voxelization_config,
        voxelization_desc,
        voxelization_tag,
    )

    args = argparse.Namespace(arch="dpvo", event_rate_mult=None, event_dt_ms=None)
    assert voxelization_tag(args) == ""
    assert "rgb-only" in voxelization_desc(args)
    row = voxelization_config(args, _cfg())
    assert row == {"rgb_only": True}
