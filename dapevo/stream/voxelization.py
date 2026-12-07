"""Event voxel grids: voxelization, standardization, and the RGB packing used by augmentation.

`to_voxel_grid` follows DEVO's `devo/utils/event_utils.py::to_voxel_grid`; `evs2rgb` and
`rgb2evs` are from DEVO.
"""

from __future__ import annotations

import numpy as np
import torch


def to_voxel_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    ps: np.ndarray,
    h: int,
    w: int,
    nbins: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Trilinear voxelization of `(x, y, t, polarity)` events into `(nbins, H, W)`.

    Same math as DEVO's `to_voxel_grid`. Computed on `device`, returned on CPU.
    """
    voxel_grid = torch.zeros(nbins, h, w, dtype=torch.float32, device=device)
    voxel_grid_flat = voxel_grid.flatten()

    duration = ts[-1] - ts[0]
    start_timestamp = ts[0]

    # float64, so the interpolation weights match DEVO's exactly.
    x = torch.from_numpy(np.ascontiguousarray(xs)).to(device).double()
    y = torch.from_numpy(np.ascontiguousarray(ys)).to(device).double()
    t = torch.from_numpy(np.ascontiguousarray(ts)).to(device).double()
    # Clone: on float64 input `.double()` is a no-op and the write below would mutate `ps`.
    polarity = torch.from_numpy(np.ascontiguousarray(ps)).to(device).double().clone()
    polarity[polarity == 0] = -1.0
    t = (t - start_timestamp) * (nbins - 1) / duration

    left_t, right_t = t.floor(), t.floor() + 1
    left_x, right_x = x.floor(), x.floor() + 1
    left_y, right_y = y.floor(), y.floor() + 1

    for lim_x in [left_x, right_x]:
        for lim_y in [left_y, right_y]:
            for lim_t in [left_t, right_t]:
                mask = (
                    (0 <= lim_x)
                    & (0 <= lim_y)
                    & (0 <= lim_t)
                    & (lim_x <= w - 1)
                    & (lim_y <= h - 1)
                    & (lim_t <= nbins - 1)
                )
                lin_idx = lim_x.long() + lim_y.long() * w + lim_t.long() * w * h
                weight = (
                    polarity
                    * (1 - (lim_x - x).abs())
                    * (1 - (lim_y - y).abs())
                    * (1 - (lim_t - t).abs())
                )
                voxel_grid_flat.index_add_(dim=0, index=lin_idx[mask], source=weight[mask].float())

    return voxel_grid.cpu() if device != "cpu" else voxel_grid


def std(voxs, sequence=True):
    """Standardize a `(b, n, c, h, w)` voxel grid over its non-zero cells; empty cells stay 0.

    Reduces over the whole clip (`sequence`) or per frame. Returned unchanged when any
    reduction group is entirely empty. Sums are float32, since a half-precision sum of
    squares overflows.
    """
    b, n, c, h, w = voxs.shape
    flat = voxs.view(b, -1) if sequence else voxs.view(b, n, -1)
    nonzero = flat != 0.0
    count = nonzero.sum(dim=-1)
    if not bool(torch.all(count > 0)):
        return flat.view(b, n, c, h, w)

    mean = flat.sum(dim=-1, dtype=torch.float32) / count
    var = flat.square().sum(dim=-1, dtype=torch.float32) / count - mean.square()
    keep = nonzero.type_as(flat)
    return (keep * (flat - mean[..., None]) / var.sqrt()[..., None]).view(b, n, c, h, w)


def evs2rgb(voxs):
    """Signed voxel -> a 3-channel image: negatives in R, positives in B, G zero."""
    pos = voxs.clamp(min=0.0)
    neg = -voxs.clamp(max=0.0)
    return torch.stack((neg, torch.zeros_like(pos), pos), dim=-3)


def rgb2evs(rgb_images):
    """Inverse of `evs2rgb`."""
    return rgb_images[..., 2, :, :] - rgb_images[..., 0, :, :]
