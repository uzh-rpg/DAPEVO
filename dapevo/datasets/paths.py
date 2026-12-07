"""Resolve a `<family>:<name>` sequence reference to paths on this machine.

`configs/datasets/<family>.yaml` holds the dataset layout and its sequence list;
`configs/datasets/roots.yaml` (template: `roots.example.yaml`) says where each family
lives locally, and `DAPEVO_<FAMILY>_ROOT` overrides one entry. A relative sequence folder
resolves against the family root, every other relative path against the sequence folder.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Path keys that live inside a sequence directory; relative values resolve against it.
SEQUENCE_RELATIVE_KEYS = (
    "rgb_dir",
    "timestamps",
    "intrinsics_file",
)

# Layout keys consumed here, not passed on to the run config.
_LAYOUT_ONLY_KEYS = ("sequences", "sequence_dir")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_DIR = _REPO_ROOT / "configs" / "datasets"
_ROOTS_FILE = _DATASETS_DIR / "roots.yaml"
_ROOTS_EXAMPLE = _DATASETS_DIR / "roots.example.yaml"


def _read_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a mapping, got {type(data).__name__}")
    return data


def _env_var_for(family: str) -> str:
    return f"DAPEVO_{family.upper()}_ROOT"


def known_families() -> List[str]:
    """Every family with a layout file, sorted."""
    return sorted(
        p.stem
        for p in _DATASETS_DIR.glob("*.yaml")
        if p.name not in ("roots.yaml", "roots.example.yaml")
    )


def family_root(family: str) -> Path:
    """Absolute root of `family`: `DAPEVO_<FAMILY>_ROOT`, else `roots.yaml`; raises if unset."""
    env = os.environ.get(_env_var_for(family))
    if env:
        return Path(env).expanduser().resolve()

    if not _ROOTS_FILE.is_file():
        raise FileNotFoundError(
            f"No dataset roots file at {_ROOTS_FILE}. Copy the template and point "
            f"its entries at your local datasets:\n"
            f"    cp {_ROOTS_EXAMPLE} {_ROOTS_FILE}\n"
            f"(or set {_env_var_for(family)} for a one-off run)"
        )

    roots = _read_yaml(_ROOTS_FILE)
    if family not in roots:
        known = ", ".join(sorted(roots)) or "<none>"
        raise KeyError(
            f"Dataset family {family!r} has no root in {_ROOTS_FILE} "
            f"(known: {known}). Add a line:\n"
            f"    {family}: /path/to/{family}\n"
            f"(or set {_env_var_for(family)})"
        )
    return Path(str(roots[family])).expanduser().resolve()


def load_layout(family: str) -> Dict[str, Any]:
    """The committed layout + sequence list for `family`."""
    path = _DATASETS_DIR / f"{family}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Unknown dataset family {family!r}: no file at {path} "
            f"(known: {', '.join(known_families()) or '<none>'})"
        )
    return _read_yaml(path)


def sequences(family: str) -> List[str]:
    """Every sequence name `family` declares, in file order."""
    return list((load_layout(family).get("sequences") or {}).keys())


def parse_ref(ref: Any) -> "Tuple[str, str] | None":
    """Split `"family:name"` into its parts; None if `ref` is not one (e.g. a path)."""
    if not isinstance(ref, str) or ":" not in ref:
        return None
    family, _, name = ref.partition(":")
    if not family or not name or "/" in family:
        return None
    return family, name


def sequence_dir(family: str, name: str) -> Path:
    """Absolute on-disk folder for one sequence."""
    layout = load_layout(family)
    template = str(layout.get("sequence_dir") or "{name}")
    return family_root(family) / template.format(name=name)


def _join(base: Path, value: Any) -> str:
    """`value` against `base` when relative; absolute values pass through."""
    p = Path(str(value)).expanduser()
    return str(p if p.is_absolute() else base / p)


def resolve(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Expand a `family:name` in `cfg["sequence"]` into absolute paths and clip settings.

    A plain directory path is returned untouched.
    """
    ref = parse_ref(cfg.get("sequence"))
    if ref is None:
        return cfg
    family, name = ref

    layout = load_layout(family)
    table = layout.get("sequences") or {}
    if name not in table:
        raise KeyError(
            f"Unknown sequence {name!r} in family {family!r}. "
            f"Known: {', '.join(table) or '<none>'}\n"
            f"(edit {_DATASETS_DIR / f'{family}.yaml'} to add it)"
        )
    entry = table[name] or {}

    # Precedence, low to high: layout defaults < sequence row < caller's config.
    defaults = {k: v for k, v in layout.items() if k not in _LAYOUT_ONLY_KEYS}
    out: Dict[str, Any] = {**defaults, **entry, **cfg}

    seq_dir = sequence_dir(family, name)
    out["sequence"] = str(seq_dir)
    for key in SEQUENCE_RELATIVE_KEYS:
        if out.get(key) is not None:
            out[key] = _join(seq_dir, out[key])

    out["sequence_ref"] = f"{family}:{name}"
    return out
