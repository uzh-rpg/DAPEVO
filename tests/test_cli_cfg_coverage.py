"""Every `DAPEVOConfig` field set in a YAML run config reaches the built config.

Runs each eval entry point in a subprocess.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import typing
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[1]

from dapevo.config import DAPEVOConfig  # noqa: E402
from dapevo.datasets.registry import DATASETS  # noqa: E402

# Fields deliberately not settable from a run config, each with a reason.
_INTENTIONALLY_FIXED: dict[str, str] = {}


def _eval_datasets() -> list[str]:
    """Datasets with an `EVAL_SPEC` (TartanEvent has its own eval driver)."""
    import importlib

    out = []
    for name in DATASETS:
        mod = importlib.import_module(f"dapevo.datasets.{name}")
        if getattr(mod, "EVAL_SPEC", None) is not None:
            out.append(name)
    return out


_ENTRY_POINTS = dict.fromkeys(_eval_datasets())

# Builds the cfg as `scripts/evaluate.py` does and prints it as JSON.
_DRIVER = """
import dataclasses, json, sys
dataset, run_cfg = sys.argv[1], sys.argv[2]
sys.argv = ["evaluate.py", "--model_config", run_cfg, "--sequence", "/tmp/x"]
from dapevo.datasets.registry import load_eval_spec
from dapevo.evaluation.cli import parse_eval_args
from dapevo.evaluation.cli import build_dapevo_cfg
cfg = build_dapevo_cfg(parse_eval_args(load_eval_spec(dataset)))
print(json.dumps(dataclasses.asdict(cfg)))
"""


# Sentinels for `Optional[T]` fields defaulting to None, chosen by the declared type
# so that a typed CLI flag accepts them.
_BY_TYPE = {bool: True, int: 7, float: 7.0, str: "_sentinel_"}


def _sentinel_for(default, declared=None):
    """A value distinct from the dataclass default, of a compatible type."""
    if isinstance(default, bool):
        return not default
    if isinstance(default, int):
        return int(default) + 7
    if isinstance(default, float):
        return float(default) + 7.0
    if isinstance(default, str):
        return default + "_x"
    if default is None and declared is not None:
        inner = [a for a in typing.get_args(declared) if a is not type(None)]
        if len(inner) == 1 and inner[0] in _BY_TYPE:
            return _BY_TYPE[inner[0]]
    return "_sentinel_"  # other: override fields copy as-is


def _sentinels() -> dict:
    base = DAPEVOConfig()
    # Resolves the `from __future__ import annotations` strings to real types.
    hints = typing.get_type_hints(DAPEVOConfig)
    out = {}
    for f in dataclasses.fields(DAPEVOConfig):
        if f.name in _INTENTIONALLY_FIXED:
            continue
        out[f.name] = _sentinel_for(getattr(base, f.name), hints.get(f.name))
    # `--debug` is store_true, so True is the only value it can carry.
    out["debug"] = True
    return out


@pytest.mark.parametrize("name", list(_ENTRY_POINTS))
def test_run_config_keys_are_not_silently_dropped(name, tmp_path):
    sentinels = _sentinels()
    run_cfg = tmp_path / "rc.json"  # valid YAML; load_run_config reads json/yaml
    run_cfg.write_text(json.dumps(sentinels))

    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)

    proc = subprocess.run(
        [sys.executable, str(driver), name, str(run_cfg)],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"{name}: driver failed:\n{proc.stderr}"
    cfg = json.loads(proc.stdout.strip().splitlines()[-1])

    dropped = sorted(k for k, v in sentinels.items() if cfg.get(k) != v)
    assert not dropped, (
        f"{name}: run-config keys silently dropped (no CLI arg, or not read by "
        f"build_dapevo_cfg): {dropped}"
    )
