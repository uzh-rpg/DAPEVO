"""Paired RGB, voxel, depth and intrinsics augmentation for training clips.

Spatial transforms are applied identically to every tensor. Color jitter follows DPVO's
`RGBDAugmentor`; voxel augmentation is applied separately in `DAPEVONet.forward`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class TartanEventAugmentor:
    """Match DPVO's `RGBDAugmentor` and add a paired voxel path."""

    def __init__(
        self, crop_size=(480, 640), max_scale_log2: float = 0.25, color_jitter: bool = True
    ):
        self.crop_size = crop_size
        self.max_scale_log2 = max_scale_log2

        if color_jitter:
            # These transforms take float tensors in [0, 1] (torchvision >= 0.13).
            import torchvision.transforms as transforms

            self.augcolor = transforms.Compose(
                [
                    transforms.ColorJitter(
                        brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2 / 3.14
                    ),
                    transforms.RandomGrayscale(p=0.1),
                    transforms.RandomInvert(p=0.1),
                ]
            )
        else:
            self.augcolor = None

    def color_transform(self, images: torch.Tensor) -> torch.Tensor:
        """Apply the same color jitter to every frame of the clip."""
        if images is None or self.augcolor is None:
            return images
        num, ch, ht, wd = images.shape
        images = images.permute(1, 2, 3, 0).reshape(ch, ht, wd * num)
        images = 255 * self.augcolor(images[[2, 1, 0]] / 255.0)
        return images[[2, 1, 0]].reshape(ch, ht, wd, num).permute(3, 0, 1, 2).contiguous()

    def spatial_transform(self, images, voxels, depths, poses, intrinsics):
        """Random rescale (>= 1.0) and center crop, applied identically to all tensors.

        `images` or `voxels` may be None; the size is read from `depths`.
        """
        ht, wd = depths.shape[1:]
        min_scale = np.log2(
            max(
                (self.crop_size[0] + 1) / float(ht),
                (self.crop_size[1] + 1) / float(wd),
            )
        )

        # Scale 2 ^ U(min_scale, max_scale_log2); min_scale keeps the crop inside.
        scale = 1.0
        if np.random.rand() < 0.8:
            scale = 2 ** np.random.uniform(max(min_scale, 0.0), self.max_scale_log2)

        intrinsics = scale * intrinsics
        ht1 = int(scale * ht)
        wd1 = int(scale * wd)

        if images is not None:
            images = F.interpolate(images.float(), (ht1, wd1), mode="bicubic", align_corners=False)
        if voxels is not None:
            voxels = F.interpolate(voxels, (ht1, wd1), mode="bilinear", align_corners=False)
        depths_4d = depths.unsqueeze(1)  # (N, 1, H, W)
        depths_4d = F.interpolate(depths_4d, (ht1, wd1), recompute_scale_factor=False)
        depths = depths_4d.squeeze(1)

        y0 = (ht1 - self.crop_size[0]) // 2
        x0 = (wd1 - self.crop_size[1]) // 2
        intrinsics = intrinsics - torch.tensor([0.0, 0.0, x0, y0])
        if images is not None:
            images = images[:, :, y0 : y0 + self.crop_size[0], x0 : x0 + self.crop_size[1]]
        if voxels is not None:
            voxels = voxels[:, :, y0 : y0 + self.crop_size[0], x0 : x0 + self.crop_size[1]]
        depths = depths[:, y0 : y0 + self.crop_size[0], x0 : x0 + self.crop_size[1]]
        return images, voxels, depths, poses, intrinsics

    # No horizontal flip, as in DPVO and DEVO: the poses would have to be mirrored too.

    def __call__(self, images, voxels, poses, depths, intrinsics):
        if images is not None and np.random.rand() < 0.5:
            images = self.color_transform(images)
        images, voxels, depths, poses, intrinsics = self.spatial_transform(
            images, voxels, depths, poses, intrinsics
        )
        return images, voxels, depths, poses, intrinsics
