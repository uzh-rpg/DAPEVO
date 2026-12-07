"""Pose, flow and event-scorer losses, following DPVO's and DEVO's training scripts."""

from __future__ import annotations

import torch

from dapevo.ops.lietorch import SE3


def kabsch_umeyama(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Optimal Sim(3) scale aligning translations `A` (gt) to `B` (pred). From DPVO."""
    n, _m = A.shape
    EA = torch.mean(A, axis=0)
    EB = torch.mean(B, axis=0)
    VarA = torch.mean((A - EA).norm(dim=1) ** 2)
    H = ((A - EA).T @ (B - EB)) / n
    _U, D, _VT = torch.svd(H)
    c = VarA / torch.trace(torch.diag(D))
    return c


def flow_residual(x: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, p2: int) -> torch.Tensor:
    """Best-of-P^2 reprojection residual per valid edge, from `(B, E, P, P, 2)` coordinates.

    `valid` is per edge `(B, E)` or per pixel `(B, E, P, P)`.
    """
    e = (x - y).norm(dim=-1)  # (B, E, P, P)
    e = e.reshape(-1, p2)
    if valid.dim() > 2:
        # A per-pixel mask requires all P*P pixels valid.
        per_edge = (valid > 0.5).reshape(valid.shape[0], valid.shape[1], -1).all(dim=-1)
    else:
        per_edge = valid > 0.5
    mask = per_edge.reshape(-1)
    if not mask.any():
        return torch.zeros(0, device=e.device, dtype=e.dtype)
    return e[mask].min(dim=-1).values


def pose_errors(P1: SE3, P2: SE3) -> tuple[torch.Tensor, torch.Tensor]:
    """Translation and rotation errors over all pose pairs, after scale alignment.

    Both inputs are world-to-camera. Returns `(tr, ro)`, one entry per ordered pair.
    """
    N = P1.shape[1]
    ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    ii = ii.reshape(-1).to(P1.data.device)
    jj = jj.reshape(-1).to(P1.data.device)
    k = ii != jj
    ii, jj = ii[k], jj[k]

    P1 = P1.inv()
    P2 = P2.inv()

    t1 = P1.matrix()[..., :3, 3]
    t2 = P2.matrix()[..., :3, 3]
    s = kabsch_umeyama(t2[0], t1[0]).detach().clamp(max=10.0)
    P1 = P1.scale(s.view(1, 1))

    dP = P1[:, ii].inv() * P1[:, jj]
    dG = P2[:, ii].inv() * P2[:, jj]
    e1 = (dP * dG.inv()).log()
    tr = e1[..., 0:3].norm(dim=-1)
    ro = e1[..., 3:6].norm(dim=-1)
    return tr, ro


def scorer_loss(
    scores: torch.Tensor,
    ba_weights: torch.Tensor,
    x_full: torch.Tensor,
    y_full: torch.Tensor,
    valid_full: torch.Tensor,
    kk_full: torch.Tensor,
    p2: int,
    m_total: int,
    m_rgb: int,
    m_evt: int,
) -> torch.Tensor:
    """DEVO scorer term: rewards a high score where BA confidence is high and residual low.

    `kk_full` is the global patch index. Within a frame, slots `[0, m_rgb)` are RGB and
    `[m_rgb, m_total)` are event; only event-slot edges contribute.
    """
    # Restrict to event-slot edges; RGB patches have no scorer output.
    slot = kk_full % m_total
    is_evt = slot >= m_rgb

    # Collapse any per-pixel dims down to per-edge.
    if valid_full.dim() > 1:
        valid_edge = (valid_full >= 0.5).reshape(valid_full.shape[0], -1).all(dim=-1)
    else:
        valid_edge = valid_full >= 0.5
    keep = is_evt & valid_edge
    if not keep.any():
        return torch.zeros((), device=scores.device)

    kk_evt = kk_full[keep]
    frame = kk_evt // m_total
    evt_local = (kk_evt % m_total) - m_rgb
    score_idx = frame * m_evt + evt_local

    e_full = (x_full - y_full).norm(dim=-1).reshape(-1, p2)[keep].min(dim=-1).values
    w_log = ba_weights.view(-1, 2)[keep].mean(dim=-1).clamp(min=1e-6).log()
    loss_a = ((-0.5 * w_log + 1) * scores.view(-1)[score_idx] * e_full).mean()
    scores_safe = torch.clamp(scores, min=1e-6)
    loss_b = (-scores_safe.log()).mean()
    return loss_a + loss_b
