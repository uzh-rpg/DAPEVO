"""Typed training configs: every setting of the two training stages, with its default.

`load_train_config` picks the stage class from the `recipe:` key and rejects keys that
stage does not have.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from dapevo.config import load_run_config
from dapevo.stream.degradations import DegradationConfig


@dataclass
class TrainConfig:
    """Settings both stages read. Where the defaults differ, these are stage 1's."""

    recipe: str = ""  # each stage class sets its own
    name: Optional[str] = None  # required
    out_dir: Optional[str] = None  # None: checkpoints/<name>

    # Data
    data_root: Optional[str] = None  # required; scripts/train.py fills both roots
    prevox_root: Optional[str] = None  # required
    train_split: Optional[str] = None  # None: every sequence under prevox_root
    val_split: Optional[str] = None  # None: no validation
    val_iters: int = 100
    n_frames: int = 15
    fmin: float = 16.0
    fmax: float = 72.0
    crop_size: Tuple[int, int] = (480, 640)
    augment: bool = True
    flow_graph_coarsen: int = 16
    num_workers: int = 8
    prefetch_factor: int = 4
    persistent_workers: bool = True
    val_num_workers: Optional[int] = None  # None: min(2, num_workers)

    # Network
    P: int = 3
    event_voxel_bins: int = 5
    event_patch_selector: str = "scorer"
    event_fnet_dim: int = 32
    rand_voxel_aug: bool = True

    # Init
    init: str = "warm_start"
    resume_ckpt: Optional[str] = None  # required by `init: resume`

    # Training
    steps: int = 100_000
    unroll_steps: int = 18
    structure_only_iters: int = 1000
    pct_start: float = 0.01
    flow_weight: float = 0.1
    pose_weight: float = 10.0
    clip: float = 10.0
    save_every: int = 2_000
    seed: int = 0

    # Validation
    val_at_step_zero: bool = True

    # Weights & Biases
    wandb: bool = False
    wandb_project: str = "dapevo-vo"
    wandb_entity: Optional[str] = None
    wandb_group: Optional[str] = None
    wandb_tags: Optional[List[str]] = None
    wandb_notes: Optional[str] = None
    wandb_mode: str = "online"  # online | offline | disabled
    wandb_dir: str = "wandb"
    wandb_run_id: Optional[str] = None
    wandb_log_every: int = 5

    def __post_init__(self) -> None:
        if self.out_dir is None and self.name is not None:
            self.out_dir = f"checkpoints/{self.name}"

    def require(self, *keys: str) -> None:
        """Raise if any of `keys` is unset."""
        missing = [k for k in keys if getattr(self, k) is None]
        if missing:
            raise ValueError(f"train config: {', '.join(missing)} must be set")


@dataclass
class EventStageConfig(TrainConfig):
    """Stage 1 (`recipe: event`): the event branch against a frozen DPVO update."""

    recipe: str = "event"

    # Init
    dpvo_ckpt: Optional[str] = None  # required by `init: warm_start`

    # Training
    M_evt: int = 80  # event patches per frame
    rand_voxel_aug_start_step: int = 2000
    lr_evt_patch: float = 8e-5
    lr_evt_scorer: float = 8e-5
    scores_weight: float = 0.05

    # Weights & Biases
    wandb_save_artifact: bool = False
    wandb_watch: bool = False
    wandb_watch_freq: int = 1000


@dataclass
class FusionStageConfig(TrainConfig, DegradationConfig):
    """Stage 2 (`recipe: fusion`): the fusion weights on top of the stage-1 checkpoint."""

    recipe: str = "fusion"

    # Data
    val_iters: int = 20

    # Network
    M: int = 96  # patches per frame, each with both descriptors

    # Init
    init: str = "stage1"
    stage1_ckpt: Optional[str] = None  # required by `init: stage1`

    # Schedule
    steps: int = 60_000
    structure_only_iters: int = 0
    pct_start: float = 0.02
    save_every: int = 4_000
    unfreeze_update_at: int = 8_000
    degrade_start_step: int = 500

    # LRs
    lr_fusion: float = 1e-4
    lr_update_heads: float = 1e-5
    lr_update_core: float = 1e-5

    # Augmentation
    modality_dropout_rgb: float = 0.05
    modality_dropout_evt: float = 0.05
    selector_prob: float = 0.0  # fraction of clips with scorer-placed patches

    # Degradation: the fields of DegradationConfig

    # Hard validation
    val_hard_scenarios: Tuple[str, ...] = ()
    val_hard_modes: Tuple[str, ...] = ("joint", "rgb_only", "event_only")
    hard_params: Optional[Dict[str, float]] = None  # None: HARD_DEFAULTS


STAGE_CONFIGS: Dict[str, Type[TrainConfig]] = {
    "event": EventStageConfig,
    "fusion": FusionStageConfig,
}


def _cast(key: str, value: Any, hint: Any) -> Any:
    """Cast a YAML value to its field type (a scalar or a tuple); None passes through."""
    if value is None:
        return None
    if typing.get_origin(hint) is typing.Union:  # Optional[X]
        hint = next(a for a in typing.get_args(hint) if a is not type(None))
    if typing.get_origin(hint) is tuple:
        hint = tuple
    if hint not in (int, float, bool, str, tuple):
        return value
    try:
        return hint(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}: expected {hint.__name__}, got {value!r}") from None


def stage_config_class(data: Dict[str, Any]) -> Type[TrainConfig]:
    """The stage class selected by `data["recipe"]`; an unknown recipe or key raises."""
    recipe = str(data.get("recipe", "")).strip().lower()
    if recipe not in STAGE_CONFIGS:
        raise ValueError(f"`recipe:` must be one of {sorted(STAGE_CONFIGS)} (got {recipe!r})")
    cls = STAGE_CONFIGS[recipe]
    unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
    if unknown:
        raise ValueError(f"unknown key(s) for `recipe: {recipe}`: {', '.join(unknown)}")
    return cls


def train_config_from_dict(data: Dict[str, Any]) -> TrainConfig:
    """Build the stage config for a flat mapping, as read from a train YAML."""
    cls = stage_config_class(data)
    hints = typing.get_type_hints(cls)
    # `recipe` keeps the class default, its normalized spelling.
    return cls(**{k: _cast(k, v, hints[k]) for k, v in data.items() if k != "recipe"})


def load_train_config(
    path: "str | Path", overrides: Optional[Dict[str, Any]] = None
) -> TrainConfig:
    """Read a train YAML with `overrides` on top and build its stage config."""
    return train_config_from_dict(load_run_config(path, overrides))
