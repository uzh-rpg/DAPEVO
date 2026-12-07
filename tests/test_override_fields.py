"""Every config flag the CLI accepts is in `cli._OVERRIDE_FIELDS`, the flags that
`build_dapevo_cfg` copies onto the `DAPEVOConfig`.
"""

from __future__ import annotations

import argparse
import dataclasses

from dapevo.config import DAPEVOConfig
from dapevo.evaluation import cli


def _config_flag_dests() -> set[str]:
    """Parser dests that name a DAPEVOConfig field and default to None."""
    parser = argparse.ArgumentParser()
    cli.add_model_cli_args(parser)
    fields = {f.name for f in dataclasses.fields(DAPEVOConfig)}
    return {a.dest for a in parser._actions if a.dest in fields and a.default is None}


def test_override_fields_covers_every_config_flag():
    missing = sorted(_config_flag_dests() - set(cli._OVERRIDE_FIELDS))
    assert not missing, (
        "these config flags are accepted by the CLI but are NOT in "
        f"cli._OVERRIDE_FIELDS, so build_dapevo_cfg drops them silently: {missing}"
    )


def test_override_fields_names_only_real_config_fields():
    """Every entry is a real field; a typo would copy nothing and never raise."""
    fields = {f.name for f in dataclasses.fields(DAPEVOConfig)}
    unknown = sorted(set(cli._OVERRIDE_FIELDS) - fields)
    assert not unknown, f"not DAPEVOConfig fields: {unknown}"
