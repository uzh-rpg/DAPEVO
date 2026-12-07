"""The datasets `--dataset <name>` accepts.

Each key is a module in this package exporting an `EVAL_SPEC` and/or a
`PREPROCESS_SPEC` (imported lazily), and also names `configs/datasets/<key>.yaml`.
"""

from __future__ import annotations

import importlib

DATASETS: tuple[str, ...] = (
    "uzh_fpv_davis",
    "hku_mono",
    "hku_stereo",
    "mvsec",
    "malapert",
    "tartan",
    "tartan_competition",
    "custom",
)


def _module(name: str):
    key = str(name).lower()
    if key not in DATASETS:
        raise ValueError(
            f"unknown dataset {name!r}. Available: {', '.join(DATASETS)}. "
            "TartanEvent has its own driver (scripts/evaluate_tartanevent.py)."
        )
    return key, importlib.import_module(f"dapevo.datasets.{key}")


def load_preprocess_spec(name: str):
    """The `PreprocessSpec` for `name`; exits if the dataset has none."""
    key, mod = _module(name)
    spec = getattr(mod, "PREPROCESS_SPEC", None)
    if spec is None:
        raise SystemExit(f"{key} has no preprocessing spec (nothing to preprocess).")
    spec.key = key
    return spec


def load_eval_spec(name: str):
    """The `DatasetEvalSpec` for `name`."""
    key, mod = _module(name)
    spec = getattr(mod, "EVAL_SPEC", None)
    if spec is None:
        raise SystemExit(
            f"{key} has no evaluation spec. TartanEvent is evaluated by "
            "scripts/evaluate_tartanevent.py, which has its own driver."
        )
    spec.key = key
    return spec
