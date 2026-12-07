"""Parameter groups, freezing and LR schedules shared by the training recipes.

The `event` recipe trains only the event patchifier. The `fusion` recipe keeps both
patchifiers frozen, trains the fusion weights from step 0 and releases the update
operator at `unfreeze_update_at`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

import torch

# Parameter groups

G_EVT_PATCH = "evt_patch"  # patchify_evt.fnet + patchify_evt.inet
G_EVT_SCORER = "evt_scorer"  # patchify_evt.scorer
G_UPDATE_HEADS = "update_heads"  # update.corr + update.d + update.w
G_UPDATE_CORE = "update_core"  # update.{c1,c2,agg_kk,agg_ij,gru,norm}
G_FUSION = "fusion"  # update.gate + fuse_inp

# Trailing dots keep a prefix from matching a longer module name.
_UPDATE_HEAD_PREFIXES = ("update.corr.", "update.d.", "update.w.")
_UPDATE_CORE_PREFIXES = (
    "update.c1.",
    "update.c2.",
    "update.agg_kk.",
    "update.agg_ij.",
    "update.gru.",
    "update.norm.",
)
# The fusion weights: not in DPVO, and the only ones stage 2 trains from scratch.
_FUSION_PREFIXES = (
    "update.gate.",  # per-edge correlation fusion
    "fuse_inp.",  # per-patch context fusion
)


def group_of(
    name: str,
    *,
    include_core: bool,
    include_heads: bool = True,
    include_fusion: bool = False,
    include_evt_patch: bool = True,
) -> Optional[str]:
    """LR group of a parameter name, or `None` if it stays frozen.

    Each `include_*` flag makes one part trainable: the update heads (corr/d/w), the
    recurrent core, the fusion weights, the event patchifier.
    """
    if include_fusion and any(name.startswith(p) for p in _FUSION_PREFIXES):
        return G_FUSION
    if include_evt_patch and (
        name.startswith("patchify_evt.fnet.") or name.startswith("patchify_evt.inet.")
    ):
        return G_EVT_PATCH
    if include_evt_patch and name.startswith("patchify_evt.scorer."):
        return G_EVT_SCORER
    if include_heads and any(name.startswith(p) for p in _UPDATE_HEAD_PREFIXES):
        return G_UPDATE_HEADS
    if include_core and any(name.startswith(p) for p in _UPDATE_CORE_PREFIXES):
        return G_UPDATE_CORE
    # Everything else stays frozen.
    return None


def build_param_groups(
    net: torch.nn.Module,
    base_lrs: Dict[str, float],
    *,
    include_core: bool,
    include_heads: bool = True,
    include_fusion: bool = False,
    include_evt_patch: bool = True,
) -> List[Dict[str, Any]]:
    """Split `net`'s parameters into optimizer groups and freeze everything else.

    Each group dict carries `name`, `base_lr` and an initial `lr` equal to it.
    """
    buckets: Dict[str, List[torch.nn.Parameter]] = defaultdict(list)
    for name, p in net.named_parameters():
        g = group_of(
            name,
            include_core=include_core,
            include_heads=include_heads,
            include_fusion=include_fusion,
            include_evt_patch=include_evt_patch,
        )
        if g is None:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        buckets[g].append(p)

    groups: List[Dict[str, Any]] = []
    for g, params in buckets.items():
        if not params:
            continue
        if g not in base_lrs:
            raise KeyError(
                f"build_param_groups: missing base LR for group {g!r}; "
                f"got {sorted(base_lrs.keys())}"
            )
        groups.append(
            {
                "params": params,
                "name": g,
                "base_lr": float(base_lrs[g]),
                "lr": float(base_lrs[g]),
            }
        )
    return groups


def assert_update_frozen(net: torch.nn.Module) -> None:
    """Raise if any `update.*` parameter still requires grad. Guards the event stage."""
    bad = [n for n, p in net.named_parameters() if n.startswith("update.") and p.requires_grad]
    if bad:
        raise RuntimeError(f"update.* parameters are not frozen: {bad[:3]}...")


# Schedules


def phase_lr(base: float, local_step: int, total: int, warmup: int) -> float:
    """Linear warmup over `warmup` steps, then linear decay to 0 by `total`."""
    if total <= 0:
        return 0.0
    if warmup > 0 and local_step < warmup:
        return base * (local_step + 1) / warmup
    denom = max(1, total - warmup)
    return base * max(0.0, (total - local_step) / denom)


def set_group_lrs_phased(
    optimizer: torch.optim.Optimizer,
    step: int,
    steps: int,
    warmup_steps: int,
    start_steps: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Set each group's LR (linear warmup, then decay from its `base_lr`); return them by name.

    `start_steps` maps a group name to the step it starts training (default 0). Before
    that step its LR is 0; after it the schedule counts from that step, warmup included.
    """
    start_steps = start_steps or {}
    lrs: Dict[str, float] = {}
    for pg in optimizer.param_groups:
        start = int(start_steps.get(pg["name"], 0))
        if step < start:
            pg["lr"] = 0.0
            lrs[pg["name"]] = 0.0
            continue
        lr = phase_lr(pg["base_lr"], step - start, max(1, steps - start), warmup_steps)
        pg["lr"] = lr
        lrs[pg["name"]] = lr
    return lrs


def assert_fused_phase(net: torch.nn.Module, *, update_trainable: bool) -> None:
    """Raise unless the freeze state matches the fusion recipe's current phase.

    Patchifiers frozen, fusion weights trainable, update operator per `update_trainable`.
    """
    bad: List[str] = []
    for name, p in net.named_parameters():
        is_fusion = any(name.startswith(pfx) for pfx in _FUSION_PREFIXES)
        is_patchify = name.startswith("patchify_rgb.") or name.startswith("patchify_evt.")
        is_update = name.startswith("update.") and not is_fusion

        if is_fusion and not p.requires_grad:
            bad.append(f"{name}: fusion weight is frozen (must train)")
        elif is_patchify and p.requires_grad:
            bad.append(f"{name}: patchifier is trainable (must stay frozen)")
        elif is_update and p.requires_grad != update_trainable:
            want = "trainable" if update_trainable else "frozen"
            bad.append(f"{name}: update weight should be {want}")
    if bad:
        raise RuntimeError(
            "assert_fused_phase: unexpected freeze state\n  " + "\n  ".join(bad[:12])
        )


class LRView:
    """Scheduler-like `get_last_lr()` over a bare optimizer: the largest group LR."""

    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer

    def get_last_lr(self) -> List[float]:
        return [max(pg["lr"] for pg in self.optimizer.param_groups)]
