"""`to_voxel_grid` matches a copy of DEVO's stack-based voxelizer, kept here as an oracle.

The tolerance covers the nondeterministic order of CUDA `index_add_`.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dapevo.stream.voxelization import to_voxel_grid

H, W, NBINS = 48, 64, 5


def _reference_voxel_grid(xs, ys, ts, ps, h, w, nbins, device="cpu"):
    """DEVO's implementation (stack to float64). Test oracle only."""
    voxel_grid = torch.zeros(nbins, h, w, dtype=torch.float32, device=device)
    voxel_grid_flat = voxel_grid.flatten()
    ps = ps.astype(np.int8)
    ps[ps == 0] = -1
    duration = ts[-1] - ts[0]
    start = ts[0]
    features = torch.from_numpy(
        np.stack([xs.astype(np.float32), ys.astype(np.float32), ts, ps], axis=1)
    ).to(device)
    x, y = features[:, 0], features[:, 1]
    polarity = features[:, 3].float()
    t = ((features[:, 2] - start) * (nbins - 1) / duration).to(torch.float64)
    lt, rt = t.floor(), t.floor() + 1
    lx, rx = x.floor(), x.floor() + 1
    ly, ry = y.floor(), y.floor() + 1
    for limx in (lx, rx):
        for limy in (ly, ry):
            for limt in (lt, rt):
                mask = (
                    (0 <= limx)
                    & (0 <= limy)
                    & (0 <= limt)
                    & (limx <= w - 1)
                    & (limy <= h - 1)
                    & (limt <= nbins - 1)
                )
                lin = limx.long() + limy.long() * w + limt.long() * w * h
                wgt = (
                    polarity
                    * (1 - (limx - x).abs())
                    * (1 - (limy - y).abs())
                    * (1 - (limt - t).abs())
                )
                voxel_grid_flat.index_add_(0, lin[mask], wgt[mask].float())
    return voxel_grid.cpu() if device != "cpu" else voxel_grid


def _random_events(n=50_000, seed=0):
    """Mixed-polarity events, mostly in-bounds plus a few deliberately out-of-bounds."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-2, W + 1, size=n).astype(np.float32)  # some out of [0, W-1]
    ys = rng.uniform(-2, H + 1, size=n).astype(np.float32)
    ts = np.sort(rng.uniform(0.0, 1_000.0, size=n)).astype(np.float64)  # µs, non-zero duration
    ps = rng.integers(0, 2, size=n).astype(np.int8)  # {0, 1} -> mapped to {-1, 1}
    return xs, ys, ts, ps


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_matches_reference(device):
    xs, ys, ts, ps = _random_events()
    ps_before = ps.copy()

    ref = _reference_voxel_grid(xs, ys, ts, ps.copy(), H, W, NBINS, device=device)
    out = to_voxel_grid(xs, ys, ts, ps, H, W, NBINS, device=device)

    assert out.shape == (NBINS, H, W)
    assert out.dtype == torch.float32
    assert torch.allclose(out, ref, atol=1e-3), (
        f"max abs diff = {(out - ref).abs().max().item():.2e}"
    )
    # The polarity 0 -> -1 remap must not mutate the caller's array.
    assert np.array_equal(ps, ps_before)


def test_returns_on_cpu_when_device_cpu():
    xs, ys, ts, ps = _random_events(n=1_000)
    out = to_voxel_grid(xs, ys, ts, ps, H, W, NBINS, device="cpu")
    assert out.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_result_moved_to_cpu():
    xs, ys, ts, ps = _random_events(n=1_000)
    out = to_voxel_grid(xs, ys, ts, ps, H, W, NBINS, device="cuda")
    assert out.device.type == "cpu"  # return contract: compute on GPU, hand back on CPU
