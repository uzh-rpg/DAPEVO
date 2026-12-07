"""Patch-graph state container, from DPVO's `dpvo/patchgraph.py`.

Only the sliding-window graph used by local BA is kept; DPVO's loop closure is not.
"""

import numpy as np
import torch


class PatchGraph:
    """Per-frame and per-edge buffers of the patch graph."""

    def __init__(self, M, N, P, DIM, pmem, **kwargs):
        """`M` patches per frame, room for `N` frames."""
        self.P = P
        self.pmem = pmem
        self.DIM = DIM

        self.n = 0  # number of frames
        self.m = 0  # number of patches

        self.M = M
        self.N = N

        self.tstamps_ = np.zeros(self.N, dtype=np.int64)
        self.poses_ = torch.zeros(self.N, 7, dtype=torch.float, device="cuda")
        self.patches_ = torch.zeros(
            self.N, self.M, 3, self.P, self.P, dtype=torch.float, device="cuda"
        )
        self.intrinsics_ = torch.zeros(self.N, 4, dtype=torch.float, device="cuda")
        self.index_ = torch.zeros(self.N, self.M, dtype=torch.long, device="cuda")

        # initialize poses to identity matrix
        self.poses_[:, 6] = 1.0

        # store relative poses for removed frames
        self.delta = {}

        ### edge information ###
        self.net = torch.zeros(1, 0, DIM, **kwargs)
        self.ii = torch.as_tensor([], dtype=torch.long, device="cuda")
        self.jj = torch.as_tensor([], dtype=torch.long, device="cuda")
        self.kk = torch.as_tensor([], dtype=torch.long, device="cuda")
