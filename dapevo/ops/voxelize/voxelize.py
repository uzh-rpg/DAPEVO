"""Python wrapper for the CUDA voxelization kernel (`dapevo.cuda_voxelize`).

Drop-in for `dapevo.stream.voxelization.to_voxel_grid` in a single kernel launch; the
grid is returned on `device`. Accumulation order is non-deterministic.
"""

from __future__ import annotations

import numpy as np
import torch


def voxelize_events(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    ps: np.ndarray,
    h: int,
    w: int,
    nbins: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Bilinear voxelization of `(x, y, t, polarity)` events into `[nbins, H, W]`."""
    if str(device) == "cpu":
        # The kernel is CUDA-only; the CPU path uses the torch reference.
        from dapevo.stream.voxelization import to_voxel_grid

        return to_voxel_grid(xs, ys, ts, ps, h, w, nbins, device=device)

    n = int(xs.shape[0])
    if n == 0:
        return torch.zeros(nbins, h, w, dtype=torch.float32, device=device)
    duration = float(ts[-1] - ts[0])
    if duration == 0.0:  # normalization would divide by zero
        return torch.zeros(nbins, h, w, dtype=torch.float32, device=device)

    from dapevo import cuda_voxelize

    x = torch.from_numpy(np.ascontiguousarray(xs)).to(device).float()
    y = torch.from_numpy(np.ascontiguousarray(ys)).to(device).float()
    t = torch.from_numpy(np.ascontiguousarray(ts)).to(device).double()
    polarity = torch.from_numpy(np.ascontiguousarray(ps)).to(device).float()
    polarity[polarity == 0] = -1.0  # fresh tensor, the caller's ps is untouched
    t = (t - float(ts[0])) * (nbins - 1) / duration  # normalize to [0, nbins-1]

    return cuda_voxelize.forward(x, y, t, polarity, int(h), int(w), int(nbins))
