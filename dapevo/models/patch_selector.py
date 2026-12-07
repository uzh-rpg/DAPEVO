"""Event patch placement, from DEVO: the learned `Scorer` head and the samplers
(`PatchSelector`) that turn its score map into patch centroids."""

import enum

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectionMethod(str, enum.Enum):
    RANDOM = "random"
    SCORER = "scorer"


class Scorer(nn.Module):
    """Conv head scoring where to place patches: `(b, n, bins, h, w)` -> `(b, n, h/4, w/4)`."""

    def __init__(self, bins=5) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Conv2d(bins, 8, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                16,
                32,
                kernel_size=3,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3),
            nn.MaxPool2d(kernel_size=4, stride=4),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        b, n, c1, h1, w1 = x.shape  # voxels (batch,n_frames,bins,h,w)
        x = x.view(b * n, c1, h1, w1)
        scores = self.scorer(x)
        _, c2, h2, w2 = scores.shape
        return scores.view(b, n, h2, w2)


class PatchSelector:
    """Samples `patches_per_image` centroids from a score map by avg-pooled multinomial
    sampling; `grid` splits the frame into quadrants and draws equally from each, so
    `patches_per_image` must then be a multiple of 4.
    """

    def __init__(self, grid=False) -> None:
        self.grid = grid
        self.GRID = 2
        self.KERNEL_SIZE = 4

    def _grid(self, scores):
        b, n, h1, w1 = scores.shape
        scores_grid = scores.view(b * n, 1, h1, w1)  # -> (b*n,1,h1,w1)
        h2, w2 = (h1 // self.GRID, w1 // self.GRID)
        size = (h2, w2)
        scores_grid = F.unfold(
            scores_grid, kernel_size=size, stride=size
        )  # (B*N,1*h2*w2,GRID*GRID)
        scores_grid = scores_grid.view(b, n, h2, w2, self.GRID**2)  # (b,n,h2,w2,GRID*GRID)
        return scores_grid

    def _grid2_coords_up(self, idx, scores_grid):
        b, n, h2, w2, _ = scores_grid.shape
        x = idx % w2  # (b*n,patches_per_image/(GRID*GRID),GRID*GRID)
        y = torch.div(idx, w2, rounding_mode="floor")
        x[..., 1] = x[..., 1] + w2
        y[..., 2] = y[..., 2] + h2
        x[..., 3] = x[..., 3] + w2
        y[..., 3] = y[..., 3] + h2
        x = x.contiguous().view(b * n, -1)  # (b*n,patches_per_image)
        y = y.contiguous().view(b * n, -1)  # (b*n,patches_per_image)
        return (x, y)

    def _grid2_idx_up(self, idx, scores_grid):
        b, n, h2, w2, _ = scores_grid.shape
        # idx (b*n,patches_per_image/(GRID*GRID),GRID*GRID)
        (x, y) = self._grid2_coords_up(idx, scores_grid)
        idx = 2 * w2 * y + x
        idx = idx.view(b * n, -1)  # (b*n,patches_per_image)
        return idx

    def _multi(self, scores, patches_per_image):
        """Avg-pooled multinomial sampling.

        `scores` is `(b, n, h, w)`, non-negative. Returns `(x, y)`, each
        `(b*n, patches_per_image)`.
        """
        b, n, h, w = scores.shape
        # 1) avg pooling
        avg_scores = F.avg_pool2d(scores, kernel_size=self.KERNEL_SIZE, stride=self.KERNEL_SIZE)
        _, _, h1, w1 = avg_scores.shape

        # 2) multinomial sampling (with grid)
        if self.grid:
            scores_grid = self._grid(avg_scores)  # (b,n,h2,w2,GRID*GRID)
            _, _, h2, w2, _ = scores_grid.shape
            scores_t = (
                scores_grid.view(b * n, h2 * w2, (self.GRID**2))
                .transpose(-2, -1)
                .contiguous()
                .view(b * n * (self.GRID**2), h2 * w2)
            )  # (b,n,h2*w2,GRID*GRID) -> (b,n,GRID*GRID,h2*w2) -> (b*n*GRID*GRID,h2*w2)
            scores_t += 1e-7  # to fulfill non-zero sum
            idx = torch.multinomial(
                scores_t, patches_per_image // (self.GRID**2)
            )  # (b*n*GRID*GRID,patches_per_image/(GRID*GRID))
            idx = idx.view(b * n, self.GRID**2, -1).transpose(
                -2, -1
            )  # -> (b*n,patches_per_image/(GRID*GRID),GRID*GRID)
            idx = self._grid2_idx_up(idx, scores_grid)  # (b*n,patches_per_image)
        else:
            avg_scores = avg_scores.view(b * n, -1)  # (b*n,h1*w1)
            idx = torch.multinomial(avg_scores, patches_per_image)  # (b*n,patches_per_image)

        # 3) multinomial sampling for index
        idx_gather = idx[..., None].repeat(
            1, 1, self.KERNEL_SIZE * self.KERNEL_SIZE
        )  # -> (b*n,patches_per_image,KERNEL_SIZE*KERNEL_SIZE)
        avg_windows = F.unfold(
            scores.view(b * n, 1, h, w),
            kernel_size=self.KERNEL_SIZE,
            stride=self.KERNEL_SIZE,
            padding=1,
        ).transpose(-2, -1)  # -> (b*n,#windows,1*KERNEL_SIZE*KERNEL_SIZE)
        avg_windows_multi = torch.gather(
            avg_windows, -2, idx_gather
        )  # (b*n,patches_per_image,KERNEL_SIZE*KERNEL_SIZE)
        avg_windows_multi += 1e-7  # to fulfill non-zero sum
        idx_offset = torch.multinomial(avg_windows_multi.flatten(0, 1), 1).view(
            b * n, patches_per_image
        )  # (b*n*patches_per_image,1) -> (b*n,patches_per_image)
        x_offset = idx_offset % self.KERNEL_SIZE  # (b*n,patches_per_image)
        y_offset = torch.div(
            idx_offset, self.KERNEL_SIZE, rounding_mode="floor"
        )  # (b*n,patches_per_image)

        x = idx % w1  # (b*n,patches_per_image)
        y = torch.div(idx, w1, rounding_mode="floor")  # (b*n,patches_per_image)
        x = self.KERNEL_SIZE * x + x_offset
        y = self.KERNEL_SIZE * y + y_offset

        return (x, y)

    def __call__(self, scores, patches_per_image):
        """Pad `scores` `(b, n, h, w)` to a multiple of the pooling factor, sample, unpad.

        Returns `(x, y)`, each `(b*n, patches_per_image)`.
        """
        _, _, h, w = scores.shape  # (b,n,h,w)
        # preprocessing
        factor = (self.GRID * self.KERNEL_SIZE) if self.grid else self.KERNEL_SIZE
        padding_h = (factor - (h % factor)) % factor
        padding_w = (factor - (w % factor)) % factor
        padding_h_top, padding_h_bottom = (
            (padding_h // 2, padding_h // 2)
            if (padding_h % 2) == 0
            else (padding_h // 2, padding_h // 2 + 1)
        )
        padding_w_left, padding_w_right = (
            (padding_w // 2, padding_w // 2)
            if (padding_w % 2) == 0
            else (padding_w // 2, padding_w // 2 + 1)
        )

        pad = (padding_w_left, padding_w_right, padding_h_top, padding_h_bottom)
        constant_pad = nn.ConstantPad2d(pad, value=0)
        scores_padded = constant_pad(scores)
        _, _, hp, wp = scores_padded.shape  # (b,n,hp,wp)

        (x, y) = self._multi(scores_padded, patches_per_image)

        # postprocessing
        x = (x - padding_w_left).clamp(min=0, max=w - 1)
        y = (y - padding_h_top).clamp(min=0, max=h - 1)
        return (x, y)
