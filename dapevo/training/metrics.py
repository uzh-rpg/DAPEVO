"""Training loss and metrics from a forward trajectory, and the clean validation pass."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np
import torch

from dapevo.ops.lietorch import SE3
from dapevo.training.losses import flow_residual, pose_errors, scorer_loss


def _traj_to_metrics(
    traj,
    p2: int,
    use_scorer: bool,
    M: int,
    flow_weight: float,
    pose_weight: float,
    scores_weight: float,
    structure_only: bool = False,
):
    """Reduce a forward trajectory to `(loss, metrics)`.

    `structure_only` (the warm-up) drops the pose and scorer terms.
    """
    device = "cuda"
    loss = torch.zeros((), device=device)
    last_flow = last_tr = last_ro = torch.zeros((), device=device)
    last_scores = torch.zeros((), device=device)
    last_e = None

    for i, item in enumerate(traj):
        # The long tuple adds the full-edge fields the scorer loss needs.
        if len(item) >= 13:
            (v, x, y, P1, P2, kl, scores, v_full, x_full, y_full, ba_weights, kk_full, _dij) = item[
                :13
            ]
        else:
            v, x, y, P1, P2, kl = item[:6]
            scores = v_full = x_full = y_full = ba_weights = kk_full = None

        e = flow_residual(x, y, v, p2)
        fl = e.mean() if e.numel() > 0 else torch.zeros((), device=device)
        last_flow = fl
        last_e = e

        tr, ro = pose_errors(P1, P2)
        last_tr, last_ro = tr, ro

        loss = loss + flow_weight * fl
        if (not structure_only) and i >= 2:
            loss = loss + pose_weight * (tr.mean() + ro.mean())

        # No scorer loss under structure_only, where the poses are fixed to GT.
        if (not structure_only) and i == (len(traj) - 1):
            if use_scorer and scores is not None:
                # The scorer is trained event-only, so every patch slot is an event slot.
                sl = scorer_loss(
                    scores,
                    ba_weights,
                    x_full,
                    y_full,
                    v_full,
                    kk_full,
                    p2,
                    m_total=M,
                    m_rgb=0,
                    m_evt=M,
                )
                last_scores = sl
                loss = loss + scores_weight * sl

        loss = loss + kl  # kl is always 0, kept to mirror DPVO

    metrics = {
        "loss/total": loss.item(),  # flow + pose (+ scorer)
        "loss/flow": last_flow.item(),  # flow residual term
        "loss/translation": pose_weight
        * last_tr.float().mean().item(),  # pose-loss translation term
        "loss/rotation": pose_weight * last_ro.float().mean().item(),  # pose-loss rotation term
        "loss/scores": last_scores.item(),  # scorer term (0 if unused)
        "debug/kl": float(kl.item()) if torch.is_tensor(kl) else float(kl),  # always 0
        "error/rotation_rad": last_ro.float().mean().item(),  # mean pairwise rotation error (rad)
        "error/translation": last_tr.float()
        .mean()
        .item(),  # mean pairwise translation error (scale units)
        # hit rates: fraction of pairs/patches under a threshold
        "accuracy/flow_below_0.25px": (last_e < 0.25).float().mean().item()
        if last_e is not None and last_e.numel() > 0
        else 0.0,
        "accuracy/rotation_below_0.001rad": (last_ro < 0.001).float().mean().item(),
        "accuracy/rotation_below_0.01rad": (last_ro < 0.01).float().mean().item(),
        "accuracy/translation_below_0.001": (last_tr < 0.001).float().mean().item(),
        "accuracy/translation_below_0.01": (last_tr < 0.01).float().mean().item(),
    }
    return loss, metrics


def _validate(
    net: torch.nn.Module,
    val_loader,
    *,
    val_iters: int,
    M: int,
    event_only: bool = False,
    unroll_steps: int = 18,
    p2: int,
    use_scorer: bool,
    flow_weight: float,
    pose_weight: float,
    scores_weight: float,
) -> Dict[str, float]:
    """Run up to `val_iters` validation batches and return averaged metrics."""
    net.eval()
    aggregated: Dict[str, list] = defaultdict(list)
    with torch.no_grad():
        for i, data_blob in enumerate(val_loader):
            if i >= val_iters:
                break
            data_blob = data_blob[:-1]  # drop scene_id
            images, voxels, poses, disps, intrinsics = [
                x.cuda(non_blocking=True).float() for x in data_blob
            ]
            poses_se3 = SE3(poses).inv()
            traj = net(
                images,
                voxels,
                poses_se3,
                disps,
                intrinsics,
                M=M,
                event_only=event_only,
                STEPS=unroll_steps,
                structure_only=False,
            )
            _, metrics = _traj_to_metrics(
                traj,
                p2,
                False,
                M,
                flow_weight,
                pose_weight,
                scores_weight,
                structure_only=False,
            )
            for k, v in metrics.items():
                aggregated[k].append(v)
    net.train()
    return {f"val/{k}": float(np.mean(vs)) for k, vs in aggregated.items()}
