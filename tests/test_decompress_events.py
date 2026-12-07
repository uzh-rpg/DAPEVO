"""`decompress_events` writes a lossless uncompressed copy; a compressed file still
reads, with a warning."""

from __future__ import annotations

import h5py
import hdf5plugin
import numpy as np
import pytest

from dapevo.preprocess.stages import write_uncompressed_events


def _nfilters(d) -> int:
    return d.id.get_create_plist().get_nfilters()


def _blosc_events(path, n=100_003):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        g = f.create_group("events")
        for k, dt, hi in (
            ("x", np.uint16, 640),
            ("y", np.uint16, 480),
            ("t", np.int64, 10**9),
            ("p", np.int8, 2),
        ):
            g.create_dataset(
                k, data=rng.integers(0, hi, n).astype(dt), chunks=(4096,), **hdf5plugin.Blosc()
            )
        g.create_dataset("height", data=np.int32(480))
        g.create_dataset("width", data=np.int32(640))


def test_copy_is_lossless_and_uncompressed(tmp_path):
    src, dst = tmp_path / "events.h5", tmp_path / "events_uncompressed.h5"
    _blosc_events(src)
    write_uncompressed_events(src, dst, block=4096 * 3 + 7)  # blocks straddle chunks
    with h5py.File(src) as a, h5py.File(dst) as b:
        assert sorted(a["events"]) == sorted(b["events"])
        for k in ("x", "y", "t", "p"):
            assert _nfilters(a["events"][k]) > 0 and _nfilters(b["events"][k]) == 0
            assert np.array_equal(a["events"][k][()], b["events"][k][()])
        assert b["events/height"][()] == 480 and b["events/width"][()] == 640
    assert not (tmp_path / "events_uncompressed.h5.part").exists()


def test_compressed_file_reads_the_same_events_but_warns(tmp_path):
    import warnings

    from dapevo.stream.event_source import H5EventSource

    src, dst = tmp_path / "events.h5", tmp_path / "events_uncompressed.h5"
    _blosc_events(src)
    write_uncompressed_events(src, dst)

    with pytest.warns(UserWarning, match="compressed"):
        a = H5EventSource(src, time_unit="ns", clip_coords=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = H5EventSource(dst, time_unit="ns", clip_coords=False)
        H5EventSource(src, time_unit="ns", clip_coords=False, warn_if_compressed=False)

    ea, eb = a.events_in_window(1e5, 6e5), b.events_in_window(1e5, 6e5)
    for k in ("xs", "ys", "ts_us", "ps"):
        assert np.array_equal(getattr(ea, k), getattr(eb, k))
