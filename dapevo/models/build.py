"""Build the network and the tracker a `DAPEVOConfig` describes, for either arch."""

from __future__ import annotations

import math
from pathlib import Path

from dapevo.config import DAPEVOConfig
from dapevo.models.tracker import DAPEVOTracker, DPVOTracker
from dapevo.models.vonet import DAPEVONet, DPVONet, load_checkpoint, load_dpvo_checkpoint


def build_network(cfg: DAPEVOConfig):
    """Build the network for `cfg.arch` ('dapevo' or 'dpvo'), load the checkpoint,
    and return it in eval mode on CUDA."""
    print(f"[model] building {cfg.arch.upper()} ...", flush=True)
    if cfg.arch == "dpvo":
        return _build_single_modality_network(cfg)
    if cfg.arch != "dapevo":
        raise ValueError(f"unknown arch {cfg.arch!r} (expected 'dapevo' or 'dpvo')")
    network = DAPEVONet(
        event_voxel_bins=cfg.event_voxel_bins,
        event_patch_selector=cfg.event_patch_selector,
        gate_override=cfg.gate_override,
    )
    if cfg.checkpoint:
        load_checkpoint(network, _require_checkpoint(cfg.checkpoint))
    return network.cuda().eval()


def _require_checkpoint(path: str) -> str:
    """Fail with instructions, not a bare FileNotFoundError, when the weights are missing."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"checkpoint {path} not found. Download it as described in the README "
            f"(section Checkpoints), or point --checkpoint at another file."
        )
    return path


def _build_single_modality_network(cfg: DAPEVOConfig):
    """The RGB-only DPVO baseline (`arch: dpvo`).

    Fusion-only config fields raise. A missing checkpoint only warns, since an
    untrained model is still valid for timing.
    """
    for field in ("drop_modality", "gate_override"):
        if getattr(cfg, field, None) is not None:
            raise ValueError(
                f"arch={cfg.arch!r} has a single modality and no gate, so `{field}` is "
                f"meaningless (got {getattr(cfg, field)!r}). Set arch='dapevo' to use it."
            )

    network = DPVONet()
    if cfg.checkpoint:
        load_dpvo_checkpoint(network, _require_checkpoint(cfg.checkpoint))
    else:
        print(
            f"[dapevo] arch={cfg.arch} with no checkpoint: running at random init "
            "(fine for timing, meaningless for trajectory accuracy)"
        )
    return network.cuda().eval()


# Width of the training images, at which the keyframe thresholds are tuned.
TRAINING_WIDTH = 640


def scale_keyframe_thresh(thresh: "float | None", wd: int) -> "float | None":
    """`thresh` scaled from TRAINING_WIDTH to an input `wd` pixels wide, rounded
    down to whole feature-map pixels: 15 and 25 become 8 and 13 at 346 px."""
    return None if thresh is None else float(math.floor(thresh * wd / TRAINING_WIDTH))


def keyframe_thresholds(
    cfg: DAPEVOConfig, wd: int, as_given: "tuple[str, ...]" = ()
) -> "tuple[float, float | None]":
    """`(keyframe_thresh, keyframe_thresh_evt_only)` for input images `wd` pixels
    wide: the config's values scaled to `wd`, except those named in `as_given`."""

    def thresh(name: str) -> "float | None":
        value = getattr(cfg, name)
        return value if name in as_given else scale_keyframe_thresh(value, wd)

    return thresh("keyframe_thresh"), thresh("keyframe_thresh_evt_only")


def build_tracker(
    cfg: DAPEVOConfig,
    network,
    ht: int,
    wd: int,
    *,
    n_packets: "int | None" = None,
    as_given: "tuple[str, ...]" = (),
) -> DAPEVOTracker:
    """Build the tracker for `network` on `ht` x `wd` images.

    `n_packets` sizes the frame buffer; `as_given` names the keyframe thresholds to
    use unscaled (see `keyframe_thresholds`). Returns a `DPVOTracker` under `arch: dpvo`.
    """
    thresh, thresh_evt_only = keyframe_thresholds(cfg, wd, as_given)
    cls = DPVOTracker if cfg.arch == "dpvo" else DAPEVOTracker
    return cls(
        cfg,
        network,
        ht,
        wd,
        buffer_size=max(1024, (n_packets or 0) + 64),
        keyframe_thresh=thresh,
        keyframe_thresh_evt_only=thresh_evt_only,
    )
