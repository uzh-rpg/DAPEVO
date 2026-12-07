"""Every shipped train config resolves to a complete stage config, and overrides win."""

from __future__ import annotations

from pathlib import Path

import pytest

from dapevo.config import parse_overrides
from dapevo.training.config import load_train_config

_TRAIN = Path(__file__).resolve().parents[1] / "configs" / "train"


@pytest.mark.parametrize("name", [p.stem for p in sorted(_TRAIN.glob("*.yaml"))])
def test_every_shipped_train_config_resolves_to_a_runnable_config(name):
    cfg = load_train_config(_TRAIN / f"{name}.yaml")
    from dapevo.training.recipes import RECIPES

    assert cfg.recipe in RECIPES, f"{name}: unknown recipe {cfg.recipe!r}"
    # Keys every recipe reads. `data_root` / `prevox_root` are filled by scripts/train.py
    # from configs/datasets/roots.yaml.
    for key in ("name", "out_dir", "steps", "train_split", "val_split"):
        assert getattr(cfg, key) is not None, f"{name}: missing {key}"
    assert Path(cfg.train_split).is_file(), f"{name}: {cfg.train_split} not found"
    assert Path(cfg.val_split).is_file(), f"{name}: {cfg.val_split} not found"


def test_overrides_win_and_are_yaml_parsed():
    cfg = load_train_config(
        _TRAIN / "stage2_fusion.yaml",
        parse_overrides(["steps=20", "rgb_degrade_families={dark: 1.0}"]),
    )
    assert cfg.steps == 20
    assert cfg.rgb_degrade_families == {"dark": 1.0}


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="not_a_key"):
        load_train_config(_TRAIN / "stage1_event.yaml", {"not_a_key": 1})
