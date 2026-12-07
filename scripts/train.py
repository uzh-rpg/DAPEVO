"""Train DAPEVO. The config's `recipe:` key selects the training stage.

    python scripts/train.py --config configs/train/stage1_event.yaml
    python scripts/train.py --config configs/train/stage2_fusion.yaml

Stage 1 trains the event branch against a frozen DPVO update operator; stage 2 trains
the fusion on top of that checkpoint. `--override key=value ...` changes single config
fields. Run from the repo root so relative paths resolve.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

import torch

from dapevo.config import load_run_config, parse_overrides
from dapevo.training.config import stage_config_class, train_config_from_dict
from dapevo.training.recipes import RECIPES

# Path-like config fields, expanded for `~` and `$VARS`.
_PATH_KEYS = (
    "data_root",
    "prevox_root",
    "resume_ckpt",
    "dpvo_ckpt",
    "stage1_ckpt",
    "train_split",
    "val_split",
    "out_dir",
)
_ENV_OVERRIDES = (("data_root", "DAPEVO_DATA_ROOT"), ("prevox_root", "DAPEVO_PREVOX_ROOT"))
# Config key -> the configs/datasets/roots.yaml entry used when the key is unset.
_ROOT_DEFAULTS = (("data_root", "tartan"), ("prevox_root", "tartan_prevox"))


def _apply_path_env(raw: dict) -> None:
    """Fill the data roots from the environment or roots.yaml and expand every path."""
    for cfg_key, env_key in _ENV_OVERRIDES:
        v = os.environ.get(env_key)
        if v:
            raw[cfg_key] = v
    for cfg_key, family in _ROOT_DEFAULTS:
        if not raw.get(cfg_key):
            from dapevo.datasets.paths import family_root

            raw[cfg_key] = str(family_root(family))
    for k in _PATH_KEYS:
        if raw.get(k):
            raw[k] = os.path.expanduser(os.path.expandvars(str(raw[k])))


def main() -> None:
    """Load the run config, apply overrides and dispatch to its recipe."""
    parser = argparse.ArgumentParser(
        description="Train DAPEVO. The recipe is selected by the config's `recipe:` key."
    )
    parser.add_argument(
        "--config",
        "--run_config",
        dest="config",
        required=True,
        type=Path,
        help=f"Run config YAML; must set `recipe:` to one of {sorted(RECIPES)}.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=None,
        help="Inline overrides as key=value pairs (yaml-parsed).",
    )
    args = parser.parse_args()

    raw = load_run_config(args.config, parse_overrides(args.override))
    try:
        stage_config_class(raw)  # a bad recipe or key fails before the roots are resolved
        _apply_path_env(raw)
        cfg = train_config_from_dict(raw)
    except ValueError as e:
        raise SystemExit(f"Config {args.config}: {e}") from None

    print(f"[recipe] {cfg.recipe}")
    print("[config]")
    for k, v in sorted(dataclasses.asdict(cfg).items()):
        print(f"  {k}: {v!r}")
    print()

    torch.manual_seed(cfg.seed)
    RECIPES[cfg.recipe](cfg)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
