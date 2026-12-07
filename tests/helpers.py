"""Shared tracker fixtures for the tests."""

from __future__ import annotations

import torch

from dapevo.config import DAPEVOConfig
from dapevo.models.build import TRAINING_WIDTH, keyframe_thresholds
from dapevo.models.tracker import DAPEVOTracker
from dapevo.models.vonet import DAPEVONet

M_DEFAULT = 32


def make_cfg(*, M: int = M_DEFAULT, **overrides) -> DAPEVOConfig:
    """A config with compilation and timing off: their warmup would dominate every test."""
    fields = dict(
        patches_per_frame=M, update_compile=False, patchify_compile=False, profile_timing=False
    )
    fields.update(overrides)
    return DAPEVOConfig(**fields)


def build_test_tracker(
    cls,
    cfg: DAPEVOConfig,
    net,
    ht: int,
    wd: int,
    *,
    ba_iters=(2, 1, 2),
    thresh_width: int = TRAINING_WIDTH,
    **kwargs,
):
    """Build `cls` with a short BA schedule; thresholds are scaled to `thresh_width`."""
    thresh, thresh_evt_only = keyframe_thresholds(cfg, thresh_width)
    tr = cls(
        cfg, net, ht, wd, keyframe_thresh=thresh, keyframe_thresh_evt_only=thresh_evt_only, **kwargs
    )
    tr.init_ba_iters, tr.step_ba_iters, tr.terminate_ba_iters = ba_iters
    return tr


def make_tracker(
    *,
    M: int = M_DEFAULT,
    ht: int = 128,
    wd: int = 160,
    bins: int = 5,
    network: DAPEVONet | None = None,
    seed: int = 1234,
    no_motion_gate: bool = True,
    init_min_event_frac: float = 0.02,
    drop_modality: str | None = None,
    **cfg_overrides,
) -> DAPEVOTracker:
    """Build a tracker on an untrained network.

    `no_motion_gate` stubs the pre-init motion probe, which an untrained operator fails.
    """
    torch.manual_seed(seed)
    net = network if network is not None else DAPEVONet(event_voxel_bins=bins)
    net = net.cuda().eval()
    cfg = make_cfg(M=M, event_voxel_bins=bins, drop_modality=drop_modality, **cfg_overrides)
    tr = build_test_tracker(
        DAPEVOTracker, cfg, net, ht, wd, init_min_event_frac=init_min_event_frac
    )
    if no_motion_gate:
        tr.motion_probe = lambda: 999.0
    return tr
