"""The TartanEvent val split is disjoint from train."""

from __future__ import annotations

from pathlib import Path

_SPLITS = Path(__file__).resolve().parents[1] / "configs" / "splits" / "tartan"
_TRAIN_FILE = _SPLITS / "tartan_train.txt"
_VAL_FILE = _SPLITS / "tartan_val.txt"


def _read_keys(path: Path) -> list[str]:
    return [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]


def test_train_and_val_are_disjoint():
    train = set(_read_keys(_TRAIN_FILE))
    val = set(_read_keys(_VAL_FILE))
    assert train.isdisjoint(val), f"train/val overlap: {sorted(train & val)}"
