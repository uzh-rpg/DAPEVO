"""Patch correlation and patchification CUDA kernels. From DPVO.

Two entry points: `corr` (autograd, used in training) and `corr_fused`
(inference only, no backward).
"""

import torch

from dapevo import cuda_corr


class CorrLayer(torch.autograd.Function):
    """Correlate patch features against a dense feature map, one level per call."""

    @staticmethod
    def forward(ctx, fmap1, fmap2, coords, ii, jj, radius, dropout):
        """forward correlation"""
        ctx.save_for_backward(fmap1, fmap2, coords, ii, jj)
        ctx.radius = radius
        ctx.dropout = dropout
        (corr,) = cuda_corr.forward(fmap1, fmap2, coords, ii, jj, radius)

        return corr

    @staticmethod
    def backward(ctx, grad):
        """backward correlation"""
        fmap1, fmap2, coords, ii, jj = ctx.saved_tensors

        if ctx.dropout < 1:
            perm = torch.rand(len(ii), device="cuda") < ctx.dropout
            coords = coords[:, perm]
            grad = grad[:, perm]
            ii = ii[perm]
            jj = jj[perm]

        fmap1_grad, fmap2_grad = cuda_corr.backward(fmap1, fmap2, coords, ii, jj, grad, ctx.radius)

        return fmap1_grad, fmap2_grad, None, None, None, None, None


class PatchLayer(torch.autograd.Function):
    """Gather `(2*radius+2)^2` neighborhoods of a feature map around `floor(coords)`."""

    @staticmethod
    def forward(ctx, net, coords, radius):
        """forward patchify"""
        ctx.radius = radius
        ctx.save_for_backward(net, coords)

        (patches,) = cuda_corr.patchify_forward(net, coords, radius)
        return patches

    @staticmethod
    def backward(ctx, grad):
        """backward patchify"""
        net, coords = ctx.saved_tensors
        (grad,) = cuda_corr.patchify_backward(net, coords, grad, ctx.radius)

        return grad, None, None


def patchify(net, coords, radius, mode="bilinear"):
    """Extract patches at `coords`; `mode='bilinear'` interpolates them to side 2*radius+1."""

    patches = PatchLayer.apply(net, coords, radius)

    if mode == "bilinear":
        offset = (coords - coords.floor()).to(net.device)
        dx, dy = offset[:, :, None, None, None].unbind(dim=-1)

        d = 2 * radius + 1
        x00 = (1 - dy) * (1 - dx) * patches[..., :d, :d]
        x01 = (1 - dy) * (dx) * patches[..., :d, 1:]
        x10 = (dy) * (1 - dx) * patches[..., 1:, :d]
        x11 = (dy) * (dx) * patches[..., 1:, 1:]

        return x00 + x01 + x10 + x11

    return patches


def corr(fmap1, fmap2, coords, ii, jj, radius=1, dropout=1):
    """Single-level correlation with a backward pass.

    `dropout` subsamples the edges used in the backward only.
    """
    return CorrLayer.apply(fmap1, fmap2, coords, ii, jj, radius, dropout)


def corr_fused(gmap, fmap0, fmap1, coords, ii, jj, radius=3):
    """Two-level correlation in one launch, returning `(1, E, 2*49*P*P)`. Inference only.

    `coords` is the level-0 patch grid `(1, E, 2, P, P)`, `gmap` is `(1, Pall, C, P, P)`
    and the pyramids are channels-last, `(1, mem, H, W, C)`. `ii` indexes `gmap` (patch
    slot), `jj` the pyramids (frame slot).
    """
    coords = coords.contiguous()
    # 16, 14: channels staged per step and the largest staged box side in the kernel.
    (out,) = cuda_corr.forward_fused(gmap, fmap0, fmap1, coords, ii, jj, radius, 16, 14)
    return out
