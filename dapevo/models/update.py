"""The update operator, its building blocks, and the training-path correlation.

`Update` is DPVO's recurrent operator over the edge graph, except that it takes an RGB
and an event correlation volume per edge and gates them into one embedding.
"""

import torch
import torch.nn as nn

from ..ops import altcorr
from .fusion import CorrGate, GatedCorrFusion
from .geom import pyramidify
from .layout import AggLayout, GroupLayout

DIM = 384


class GatedResidual(nn.Module):
    """`x + gate(x) * res(x)` — the GRU-style residual block of the update operator."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

        self.res = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))

    def forward(self, x):
        return x + self.gate(x) * self.res(x)


class SoftAgg(nn.Module):
    """Attention-weighted pooling over the members of each group, broadcast back to edges.

    A group is the edges sharing a patch (`kk`) or a source/target frame pair (`ij`);
    `GroupLayout` supplies the padded gather index.
    """

    def __init__(self, dim=512, expand=True):
        super().__init__()
        self.dim = dim
        self.expand = expand
        self.f = nn.Linear(self.dim, self.dim)
        self.g = nn.Linear(self.dim, self.dim)
        self.h = nn.Linear(self.dim, self.dim)

    def forward(self, x: torch.Tensor, gl: GroupLayout) -> torch.Tensor:
        """`(1, E, D)` -> `(1, E, D)`."""
        x0 = x[0]  # (E, D)
        xg = x0[gl.index]  # (G, Gmax, D)
        logit = self.g(xg)
        # Padded slots -> -inf, so softmax skips them. Always applied: an all-True fast
        # path would be a torch.compile guard that culling flips mid-sequence.
        logit = logit.masked_fill(~gl.mask.unsqueeze(-1), float("-inf"))
        w = torch.softmax(logit, dim=1)  # softmax over members (per channel)
        y = (self.f(xg) * w).sum(dim=1)  # (G, D)
        out = self.h(y)[gl.inv]  # (E, D) broadcast to members
        return out.unsqueeze(0)


class GradClip(torch.autograd.Function):
    """Identity forward; clamps the backward gradient and drops NaNs."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_x):
        grad_x = torch.where(torch.isnan(grad_x), torch.zeros_like(grad_x), grad_x)
        return grad_x.clamp(min=-0.01, max=0.01)


class GradientClip(nn.Module):
    """`GradClip` as a module, so it can sit inside an `nn.Sequential` head."""

    def forward(self, x):
        return GradClip.apply(x)


class Update(GatedCorrFusion, nn.Module):
    """Recurrent update operator over the RGB and event correlation volumes.

    `corr` has width `2 * (2*49*P*P)`, RGB half then event half; the halves are encoded
    and mixed by a scalar gate. Returns `net, (delta, weight, gate)`.

    Submodule names match DPVO's operator, so its `update.*` keys load unchanged; `gate`
    is the only new one.
    """

    def __init__(self, p, dim=DIM, gate_bias_init=-2.0, gate_override=None):
        super().__init__()
        self.dim = dim
        self.corr_width = 2 * 49 * p * p  # half-width, so forward() can split
        # Width of the volume `forward` receives (both halves); `UpdateRGB` takes one.
        self.corr_in_width = 2 * self.corr_width

        self.gate = CorrGate(dim, bias_init=gate_bias_init)

        self.c1 = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))

        self.c2 = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))

        self.norm = nn.LayerNorm(dim, eps=1e-3)

        self.agg_kk = SoftAgg(dim)
        self.agg_ij = SoftAgg(dim)

        self.gru = nn.Sequential(
            nn.LayerNorm(dim, eps=1e-3),
            GatedResidual(dim),
            nn.LayerNorm(dim, eps=1e-3),
            GatedResidual(dim),
        )

        def _corr_mlp():
            return nn.Sequential(
                nn.Linear(self.corr_width, dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim, eps=1e-3),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim),
            )

        # One encoder for both volumes, so the gate interpolates in a shared space.
        self.corr = _corr_mlp()

        self.d = nn.Sequential(nn.ReLU(inplace=False), nn.Linear(dim, 2), GradientClip())

        self.w = nn.Sequential(
            nn.ReLU(inplace=False), nn.Linear(dim, 2), GradientClip(), nn.Sigmoid()
        )

        # Eval-time ablation: a constant gate (0 = RGB only, 1 = events only). Set at
        # construction; changing it later would recompile the operator.
        self.gate_override = None if gate_override is None else float(gate_override)
        # Mean gate of the most recent training forward (0-dim tensor), for logging.
        self._last_gate_mean: "torch.Tensor | None" = None

    def forward(self, net, inp, corr, ii, jj, kk, layout=None, rgb_valid=None, evt_valid=None):
        """`layout` is the cached `AggLayout`; it is built on the fly when omitted."""
        corr_fused, g = self.fuse_corr(corr, rgb_valid, evt_valid)

        net = net + inp + corr_fused
        net = self.norm(net)

        if layout is None:
            layout = AggLayout.build(ii, jj, kk)

        # Masks take `net`'s dtype, since `.float()` would break fp16 inference.
        mask_ix = (layout.ix >= 0).to(net.dtype).reshape(1, -1, 1)
        mask_jx = (layout.jx >= 0).to(net.dtype).reshape(1, -1, 1)
        net = net + self.c1(mask_ix * net[:, layout.ix])
        net = net + self.c2(mask_jx * net[:, layout.jx])

        net = net + self.agg_kk(net, layout.kk)
        net = net + self.agg_ij(net, layout.ij)

        net = self.gru(net)
        return net, (self.d(net), self.w(net), g)


class CorrBlock:
    """Two-level correlation of patch descriptors against a frame's feature pyramid.

    The autograd path, used by training; inference uses `altcorr.corr_fused`.
    """

    def __init__(self, fmap, gmap, radius=3, dropout=0.2, levels=(1, 4)):
        self.dropout = dropout
        self.radius = radius
        self.levels = levels
        self.gmap = gmap
        self.pyramid = pyramidify(fmap, lvls=levels)

    def __call__(self, ii, jj, coords):
        corrs = []
        for i in range(len(self.levels)):
            corrs += [
                altcorr.corr(
                    self.gmap,
                    self.pyramid[i],
                    coords / self.levels[i],
                    ii,
                    jj,
                    self.radius,
                    self.dropout,
                )
            ]
        return torch.stack(corrs, -1).view(1, len(ii), -1)
