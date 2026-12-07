"""Fusion modules for a patch's RGB and event streams.

`CorrGate` mixes the two correlation embeddings per edge and `ContextFusion` merges the
two per-patch context vectors. Both start close to RGB-only (gate at g ~ 0.12, context
residual at zero), so a DPVO warm start is preserved.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CorrGate(nn.Module):
    """Scalar per-edge gate `g` in [0, 1]; the caller forms `(1 - g) * e_rgb + g * e_evt`.

    `bias_init` starts it at g ~ 0.12: not zero, so the event branch still gets gradient.
    """

    def __init__(self, dim: int, bias_init: float = -2.0):
        super().__init__()
        self.fc = nn.Linear(2 * dim, 1)
        nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, bias_init)

    def forward(self, e_rgb: torch.Tensor, e_evt: torch.Tensor) -> torch.Tensor:
        """`(1,E,D) x (1,E,D) -> (1,E,1)` gate in [0, 1]."""
        return torch.sigmoid(self.fc(torch.cat([e_rgb, e_evt], dim=-1)))


def clamp_gate(
    g: torch.Tensor,
    rgb_valid: torch.Tensor | None = None,
    evt_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Clamp `g` to the modality that is present on edges where the other is missing.

    The masks are per edge, `(E,)` or broadcastable to `g`'s `(1, E, 1)`; `None` means
    valid everywhere. An edge with neither modality ends at g = 1.
    Returns `(g, free)`, with `free` the mask of unclamped edges (None without masks).
    """
    free = None

    def _m(mask):
        return mask.reshape(1, -1, 1)

    if evt_valid is not None:
        m = _m(evt_valid)
        g = torch.where(m, g, torch.zeros_like(g))
        free = m
    if rgb_valid is not None:
        m = _m(rgb_valid)
        g = torch.where(m, g, torch.ones_like(g))
        free = m if free is None else (free & m)

    return g, free


def gate_mean(g: torch.Tensor, free: torch.Tensor | None) -> torch.Tensor:
    """Mean gate over the edges `clamp_gate` left free, as a 0-dim tensor on device."""
    if free is None:
        return g.detach().mean()
    return (g.detach() * free).sum() / free.sum().clamp(min=1)


class GatedCorrFusion:
    """Mixin with the dual-correlation fusion shared by the fused update operators.

    The host module defines `corr`, `corr_width`, `gate` and `gate_override`.
    """

    def fuse_corr(self, corr, rgb_valid=None, evt_valid=None):
        """Split the dual correlation volume, gate the two halves, return `(fused, g)`.

        `rgb_valid` / `evt_valid` are the per-edge masks of `clamp_gate`.
        """
        corr_rgb, corr_evt = corr.split(self.corr_width, dim=-1)
        e_rgb = self.corr(corr_rgb)
        e_evt = self.corr(corr_evt)

        if self.gate_override is None:
            g = self.gate(e_rgb, e_evt)
        else:
            g = torch.full_like(e_rgb[..., :1], float(self.gate_override))

        g, free = clamp_gate(g, rgb_valid, evt_valid)
        if self.training:
            # Logged by the fusion recipe.
            self._last_gate_mean = gate_mean(g, free)

        # Interpolate, not add: keeps the scale the pretrained operator was trained on.
        return (1.0 - g) * e_rgb + g * e_evt, g


class ContextFusion(nn.Module):
    """Fuse the per-patch context vectors: `inp_rgb + mlp(cat([inp_rgb, inp_evt]))`.

    The MLP's last layer is zero-initialized, so the output starts as exactly `inp_rgb`.
    """

    def __init__(self, dim: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )
        # Zero output at init, non-zero gradient.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, inp_rgb: torch.Tensor, inp_evt: torch.Tensor) -> torch.Tensor:
        """`(..., D) x (..., D) -> (..., D)`."""
        return inp_rgb + self.mlp(torch.cat([inp_rgb, inp_evt], dim=-1))
