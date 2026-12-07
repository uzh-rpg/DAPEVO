"""Windowed bundle adjustment CUDA kernel. From DPVO."""

import torch  # noqa: F401  loads libtorch before the extension

from dapevo import cuda_ba


def BA(poses, patches, intrinsics, target, weight, lmbda, ii, jj, kk, t0, t1, iterations):
    """Gauss-Newton on poses and patch inverse depths over the window [t0, t1).

    Updates `poses` and `patches` in place; the pose at t0 is held fixed. Edges
    are the triplets (ii, jj, kk).
    """
    return cuda_ba.forward(
        poses.data, patches, intrinsics, target, weight, lmbda, ii, jj, kk, t0, t1, iterations
    )
