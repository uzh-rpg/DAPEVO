"""Runtime configuration for a DAPEVO run, and the reader for run-config files."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DAPEVOConfig:
    """Hyperparameters of the DAPEVO tracker.

    Each patch has an RGB and an event descriptor at the same pixel, so the two sensors
    must be spatially registered.
    """

    # 'dapevo' (RGB + events, gated) or 'dpvo' (RGB-only baseline, no event branch).
    arch: str = "dapevo"

    # Trained checkpoint. Under 'dpvo' this is DPVO's release checkpoint.
    checkpoint: Optional[str] = None

    # Patches per keyframe; each carries both descriptors.
    patches_per_frame: int = 96

    # Patch centroids: 'random' (uniform, as in training) or 'event_scorer'.
    patch_selector: str = "random"

    # None | 'rgb' | 'evt': zero that modality's correlation and context at eval.
    drop_modality: Optional[str] = None

    # Ablation: fixed gate value on every edge (0 = RGB only, 1 = events only).
    gate_override: Optional[float] = None

    # Keep only the camera frames where (index + rgb_phase) % rgb_stride == 0.
    rgb_stride: int = 1
    rgb_phase: int = 0

    # Event patchifier's own selector: 'scorer' or 'random'.
    # 'scorer' is required by `patch_selector: event_scorer`.
    event_patch_selector: str = "scorer"

    # Temporal bins of the event voxel grid (checkpoints use 5).
    event_voxel_bins: int = 5

    # Keyframe culling: 'subgraph' measures each candidate against frames of its own
    # modality; 'original' is DPVO's rule. Identical when every frame has both modalities.
    keyframe_culling: str = "subgraph"

    # BA window and patch graph. keyframe_thresh is in feature-map pixels (image / 4)
    # at the 640 px training width; `build_tracker` scales it to the input width.
    optimization_window: int = 10
    patch_lifetime: int = 13
    removal_window: int = 22
    keyframe_thresh: float = 15.0

    # Age of the culling candidate in frames; must be below optimization_window.
    keyframe_index: int = 4

    # Culling threshold for RGB-less frames. None uses keyframe_thresh.
    # Must be >= keyframe_thresh under 'subgraph'.
    keyframe_thresh_evt_only: Optional[float] = None

    # Wait for 8 frames that carry RGB before initializing.
    init_requires_joint: bool = True

    # Do not track event-only packets whose voxel has less than `min_event_frac` of its
    # cells non-zero (0.0: only an all-zero voxel).
    skip_empty_event_voxels: bool = True
    min_event_frac: float = 0.0

    # torch.compile the update operator. Adds a one-time warmup per process.
    update_compile: bool = True

    # torch.compile the patchify path with CUDA graphs. Same warmup caveat.
    patchify_compile: bool = True

    # Verbose logging and diagnostic JSONs; per-component CUDA timing.
    debug: bool = False
    profile_timing: bool = True

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DAPEVOConfig":
        """Build a config from `payload`; unknown keys are ignored, missing ones default."""
        fields = {f.name for f in dataclasses.fields(cls)}
        defaults = cls()
        return cls(**{name: payload.get(name, getattr(defaults, name)) for name in fields})

    def to_json(self, path: str) -> None:
        """Write the config to `path` as JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


def arch_has_events(arch: "str | None") -> bool:
    """True if the architecture reads the event stream. `None` means the default arch."""
    return (arch or DAPEVOConfig.arch) != "dpvo"


def load_run_config(
    path: "str | Path | None", overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """The mapping in a JSON or YAML run config (`{}` for no path), `overrides` on top."""
    data: Any = {}
    if path is not None:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"run config not found: {p}")
        suffix = p.suffix.lower()
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        elif suffix in (".yaml", ".yml"):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            raise ValueError(
                f"Unsupported run config extension {p.suffix!r}. Use .json or .yaml/.yml"
            )
        data = data or {}
        if not isinstance(data, dict):
            raise TypeError(f"run config must be a mapping, got {type(data)} in {p}")
    return {**data, **(overrides or {})}


def parse_overrides(items: Optional[List[str]]) -> Dict[str, Any]:
    """Parse `key=value` command-line overrides; values go through the YAML parser."""
    out: Dict[str, Any] = {}
    for kv in items or []:
        if "=" not in kv:
            raise ValueError(f"bad override {kv!r}; expected key=value")
        k, v = kv.split("=", 1)
        try:
            out[k.strip()] = yaml.safe_load(v)
        except yaml.YAMLError:
            out[k.strip()] = v
    return out
