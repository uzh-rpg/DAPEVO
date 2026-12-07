"""`altcorr.corr_fused` matches a plain-torch reference of the same correlation volume."""

import pytest
import torch

from dapevo.ops import altcorr

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

P, R, C, PMEM, MEM, M = 3, 3, 128, 36, 36, 16
D = 2 * R + 1  # 7 offsets per axis
H0, W0, H1, W1 = 30, 40, 8, 10


def _inputs(E, device="cuda", dtype=torch.float32, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    gmap = torch.randn(1, PMEM * M, C, P, P, device=device, dtype=dtype, generator=g)
    f0 = torch.randn(1, MEM, C, H0, W0, device=device, dtype=dtype, generator=g)
    f1 = torch.randn(1, MEM, C, H1, W1, device=device, dtype=dtype, generator=g)
    ii = torch.randint(0, PMEM * M, (E,), device=device, generator=g).long()
    jj = torch.randint(0, MEM, (E,), device=device, generator=g).long()
    return gmap, f0, f1, ii, jj


def _grid_coords(centers):
    """(N,2) centers -> (1,N,2,P,P) real 3x3 patch grids, one feature-cell apart."""
    E = centers.shape[0]
    off = torch.arange(P, device=centers.device).float() - P // 2
    co = torch.zeros(1, E, 2, P, P, device=centers.device, dtype=torch.float32)
    co[:, :, 0] = centers[:, 0].view(1, E, 1, 1) + off.view(1, 1, 1, P)
    co[:, :, 1] = centers[:, 1].view(1, E, 1, 1) + off.view(1, 1, P, 1)
    return co.contiguous()


def _reference(gmap, fmap, coords, ii, jj, scale):
    """One pyramid level, `(1, E, 49, P, P)`.

    Dots 8 integer taps per axis at `floor(coord) + (tap - R)` (zero out of bounds)
    against the patch descriptor, then blends the 8x8 taps to 7x7 bilinearly.
    """
    E = ii.numel()
    _, _, Ch, H, W = fmap.shape
    Dt = 2 * R + 2  # 8 integer taps
    g = gmap[0, ii].float()  # (E, C, P, P)
    xy = coords[0].float() / scale  # (E, 2, P, P)
    x, y = xy[:, 0], xy[:, 1]
    fx, fy = torch.floor(x), torch.floor(y)
    dx, dy = x - fx, y - fy

    taps = torch.zeros(E, Dt, Dt, P, P, device=gmap.device, dtype=torch.float32)
    f = fmap[0, jj].float()  # (E, C, H, W)
    for ti in range(Dt):
        for tj in range(Dt):
            iy = (fy + (ti - R)).long()
            ix = (fx + (tj - R)).long()
            ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            iyc, ixc = iy.clamp(0, H - 1), ix.clamp(0, W - 1)
            flat = (iyc * W + ixc).view(E, 1, -1).expand(-1, Ch, -1)
            samp = torch.gather(f.reshape(E, Ch, -1), 2, flat).view(E, Ch, P, P)
            taps[:, ti, tj] = (samp * g).sum(dim=1) * ok.float()

    d = 2 * R + 1  # 7 blended outputs
    dx_, dy_ = dx.unsqueeze(1).unsqueeze(1), dy.unsqueeze(1).unsqueeze(1)
    out = (
        (1 - dy_) * (1 - dx_) * taps[:, :d, :d]
        + (1 - dy_) * dx_ * taps[:, :d, 1:]
        + dy_ * (1 - dx_) * taps[:, 1:, :d]
        + dy_ * dx_ * taps[:, 1:, 1:]
    )
    # The kernel's x-window is the outer axis (flat index
    # `(((wjj*7 + wii)*P + i0)*P + j0)*2 + lvl`), so transpose from (y, x).
    return out.transpose(1, 2).reshape(1, E, d * d, P, P)


def _hwc(f):
    """`(1, mem, C, H, W)` -> the channels-last `(1, mem, H, W, C)` the kernel reads."""
    return f.permute(0, 1, 3, 4, 2).contiguous()


def _both_levels(gmap, f0, f1, co, ii, jj):
    """The kernel's `(1, E, 2*49*P*P)` layout, assembled from the two references."""
    l0 = _reference(gmap, f0, co, ii, jj, scale=1.0)
    l1 = _reference(gmap, f1, co, ii, jj, scale=4.0)
    return torch.stack([l0, l1], dim=-1).view(1, ii.numel(), -1)


def test_matches_a_torch_reference():
    """The staged volume is the plain gather-and-dot volume."""
    g = torch.Generator(device="cuda").manual_seed(7)
    centers = (
        torch.rand(128, 2, device="cuda", generator=g) * torch.tensor([36.0, 26.0], device="cuda")
        + 2.0
    )
    co = _grid_coords(centers)
    gmap, f0, f1, ii, jj = _inputs(co.shape[1])

    got = altcorr.corr_fused(gmap, _hwc(f0), _hwc(f1), co, ii, jj, R)
    ref = _both_levels(gmap, f0, f1, co, ii, jj)

    assert got.shape == ref.shape
    assert torch.isfinite(got).all()
    # fp32 on both sides, but a different summation order over the 128 channels.
    assert torch.allclose(got, ref, atol=5e-3, rtol=1e-3), (got - ref).abs().max().item()


def test_off_frame_patches_read_zero():
    """A patch reprojected off the map contributes nothing rather than garbage."""
    centers = torch.tensor([[-50.0, -50.0], [500.0, 500.0]], device="cuda")
    co = _grid_coords(centers)
    gmap, f0, f1, ii, jj = _inputs(2)
    got = altcorr.corr_fused(gmap, _hwc(f0), _hwc(f1), co, ii, jj, R)
    assert torch.equal(got, torch.zeros_like(got))
