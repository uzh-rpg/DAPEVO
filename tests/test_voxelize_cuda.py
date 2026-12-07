"""The CUDA voxelization kernel (`voxelize_events`) matches `to_voxel_grid`.

Both accumulate in nondeterministic order, hence a tolerance.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch

from dapevo.stream.voxelization import to_voxel_grid

_HAVE_EXT = importlib.util.find_spec("dapevo.cuda_voxelize") is not None
_SKIP = not (torch.cuda.is_available() and _HAVE_EXT)
_REASON = "needs CUDA + built dapevo.cuda_voxelize extension"

H, W, NBINS = 48, 64, 5


def _random_events(n=50_000, seed=0):
    """Mixed-polarity events, mostly in-bounds plus a few deliberately out-of-bounds."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-2, W + 1, size=n).astype(np.float32)
    ys = rng.uniform(-2, H + 1, size=n).astype(np.float32)
    ts = np.sort(rng.uniform(0.0, 1_000.0, size=n)).astype(np.float64)  # µs, non-zero span
    ps = rng.integers(0, 2, size=n).astype(np.int8)  # {0,1} -> {-1,1}
    return xs, ys, ts, ps


@pytest.mark.skipif(_SKIP, reason=_REASON)
def test_matches_reference():
    from dapevo.ops.voxelize import voxelize_events

    xs, ys, ts, ps = _random_events()
    ps_before = ps.copy()

    ref = to_voxel_grid(xs, ys, ts, ps.copy(), H, W, NBINS, device="cuda")  # returns CPU
    out = voxelize_events(xs, ys, ts, ps, H, W, NBINS, device="cuda")

    assert out.shape == (NBINS, H, W)
    assert out.dtype == torch.float32
    assert out.device.type == "cuda"  # return contract: stays on-device (no .cpu() roundtrip)
    assert torch.allclose(out.cpu(), ref, atol=1e-3), (
        f"max abs diff = {(out.cpu() - ref).abs().max().item():.2e}"
    )
    assert np.array_equal(ps, ps_before)  # caller's ps not mutated


@pytest.mark.skipif(_SKIP, reason=_REASON)
def test_empty_and_zero_duration_return_zeros():
    from dapevo.ops.voxelize import voxelize_events

    empty = voxelize_events(
        np.empty(0, np.float32),
        np.empty(0, np.float32),
        np.empty(0, np.float64),
        np.empty(0, np.int8),
        H,
        W,
        NBINS,
        device="cuda",
    )
    assert empty.shape == (NBINS, H, W) and float(empty.abs().sum()) == 0.0

    ts_const = np.full(10, 5.0, np.float64)  # zero span
    flat = voxelize_events(
        np.zeros(10, np.float32),
        np.zeros(10, np.float32),
        ts_const,
        np.ones(10, np.int8),
        H,
        W,
        NBINS,
        device="cuda",
    )
    assert float(flat.abs().sum()) == 0.0


def test_cpu_falls_back_to_reference():
    """device='cpu' falls back to the torch reference and needs no CUDA extension."""
    from dapevo.ops.voxelize import voxelize_events

    xs, ys, ts, ps = _random_events(n=1_000)
    out = voxelize_events(xs, ys, ts, ps, H, W, NBINS, device="cpu")
    ref = to_voxel_grid(xs, ys, ts, ps, H, W, NBINS, device="cpu")
    assert out.device.type == "cpu"
    assert torch.allclose(out, ref)
