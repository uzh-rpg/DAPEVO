"""The two patchifiers: RGB and event-voxel feature pyramids, and the patches cut from them.

A single set of centroids is drawn once and both are sampled there (see
`DAPEVONet.patchify`), so a patch carries both descriptors at the same pixel.
"""

import torch
import torch.nn as nn

from ..ops import altcorr
from .extractor import BasicEncoder4, BasicEncoder4Evs
from .geom import coords_grid_with_index
from .patch_selector import PatchSelector, Scorer, SelectionMethod
from .update import DIM


class PatchifierRGB(nn.Module):
    """RGB feature pyramids: `fnet` for matching (128-d), `inet` for context (384-d)."""

    def __init__(self, patch_size=3):
        super().__init__()
        self.patch_size = patch_size
        self.fnet = BasicEncoder4(output_dim=128, norm_fn="instance")
        self.inet = BasicEncoder4(output_dim=DIM, norm_fn="none")

    def forward(self, images, patches_per_image=80, disps=None):
        """Extract `patches_per_image` patches per frame at uniformly random centroids."""
        fmap = self.fnet(images) / 4.0
        imap = self.inet(images) / 4.0

        b, n, c, h, w = fmap.shape
        P = self.patch_size

        x = torch.randint(1, w - 1, size=[n, patches_per_image], device="cuda")
        y = torch.randint(1, h - 1, size=[n, patches_per_image], device="cuda")

        coords = torch.stack([x, y], dim=-1).float()
        imap = altcorr.patchify(imap[0], coords, 0).view(b, -1, DIM, 1, 1)
        gmap = altcorr.patchify(fmap[0], coords, P // 2).view(b, -1, 128, P, P)

        if disps is None:
            disps = torch.ones(b, n, h, w, device="cuda")

        grid, _ = coords_grid_with_index(disps, device=fmap.device)
        patches = altcorr.patchify(grid[0], coords, P // 2).view(b, -1, 3, P, P)

        index = torch.arange(n, device="cuda").view(n, 1)
        index = index.repeat(1, patches_per_image).reshape(-1)

        return fmap, gmap, imap, patches, index


class PatchifierEvent(nn.Module):
    """Event-voxel feature pyramids, plus the learned placement `Scorer`.

    `patch_selector` chooses the centroids when this patchifier places the patches
    itself (stage 1): 'scorer' uses the learned score map, 'random' is uniform.
    """

    def __init__(
        self,
        patch_size=3,
        dim_inet=DIM,
        dim_fnet=128,
        dim=32,
        patch_selector=SelectionMethod.SCORER,
        bins=5,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.dim_inet = dim_inet
        self.dim_fnet = dim_fnet
        self.patch_selector = patch_selector.lower()
        self.bins = bins
        self.fnet = BasicEncoder4Evs(bins=bins, output_dim=dim_fnet, dim=dim, norm_fn="instance")
        self.inet = BasicEncoder4Evs(bins=bins, output_dim=dim_inet, dim=dim, norm_fn="none")
        if self.patch_selector == SelectionMethod.SCORER:
            self.scorer = Scorer(bins)

    def forward(self, images, patches_per_image=80, disps=None):
        """Extract `patches_per_image` patches per frame from the voxel grid."""
        fmap = self.fnet(images) / 4.0
        imap = self.inet(images) / 4.0

        b, n, c, h, w = fmap.shape
        P = self.patch_size

        if self.patch_selector == SelectionMethod.RANDOM:
            x = torch.randint(1, w - 1, size=[n, patches_per_image], device="cuda")
            y = torch.randint(1, h - 1, size=[n, patches_per_image], device="cuda")
        elif self.patch_selector == SelectionMethod.SCORER:
            scores = torch.sigmoid(self.scorer(images))
            if self.training:
                # Draw 3x candidates and keep the highest-scoring third.
                x = torch.randint(0, w - 2, size=[n, 3 * patches_per_image], device="cuda")
                y = torch.randint(0, h - 2, size=[n, 3 * patches_per_image], device="cuda")
                coords = torch.stack([x, y], dim=-1).float()
                scores = altcorr.patchify(scores[0, :, None], coords, 0).view(
                    n, 3 * patches_per_image
                )
                vx, ix = torch.sort(scores, dim=1)
                x, y = x + 1, y + 1
                x = torch.gather(x, 1, ix[:, -patches_per_image:])
                y = torch.gather(y, 1, ix[:, -patches_per_image:])
                scores = vx[:, -patches_per_image:].contiguous().view(n, patches_per_image)
            else:
                x, y = PatchSelector(grid=True)(scores, patches_per_image)
                coords = torch.stack([x, y], dim=-1).float()
                scores = altcorr.patchify(scores[0, :, None], coords, 0).view(n, patches_per_image)
                x, y = x + 1, y + 1
        else:
            raise NotImplementedError(f"unknown event patch selector {self.patch_selector!r}")

        coords = torch.stack([x, y], dim=-1).float()
        imap = altcorr.patchify(imap[0], coords, 0).view(b, -1, self.dim_inet, 1, 1)
        gmap = altcorr.patchify(fmap[0], coords, P // 2).view(b, -1, self.dim_fnet, P, P)

        if disps is None:
            disps = torch.ones(b, n, h, w, device="cuda")

        grid, _ = coords_grid_with_index(disps, device=fmap.device)
        patches = altcorr.patchify(grid[0], coords, P // 2).view(b, -1, 3, P, P)

        index = torch.arange(n, device="cuda").view(n, 1)
        index = index.repeat(1, patches_per_image).reshape(-1)

        if self.training and self.patch_selector == SelectionMethod.SCORER:
            return fmap, gmap, imap, patches, index, scores
        return fmap, gmap, imap, patches, index
