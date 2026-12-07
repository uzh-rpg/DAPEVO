"""Evaluate DAPEVO on any registered dataset.

    python scripts/evaluate.py --sequence uzh_fpv_davis:indoor_forward_7
    python scripts/evaluate.py --dataset uzh_fpv_davis

`--sequence <dataset>:<name>` runs one sequence; `--dataset <name>` alone runs every
sequence of the dataset, and `--split <file>` a list of them, all in one process.
TartanEvent has its own driver, `scripts/evaluate_tartanevent.py`.
"""

from __future__ import annotations

import sys

from dapevo.datasets.paths import parse_ref
from dapevo.datasets.registry import DATASETS, load_eval_spec
from dapevo.evaluation.evaluate import run_eval_main


def _flag_value(argv: list[str], flag: str) -> "str | None":
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _pop_dataset(argv: list[str]) -> "str | None":
    """Pop `--dataset <name>` from argv, falling back to `--sequence <dataset>:<name>`.

    Runs first because the parser's flags come from the dataset's spec.
    """
    for i, a in enumerate(argv):
        if a == "--dataset" and i + 1 < len(argv):
            argv.pop(i)
            return argv.pop(i)  # the value, now at i
        if a.startswith("--dataset="):
            argv.pop(i)
            return a.split("=", 1)[1]
    ref = parse_ref(_flag_value(argv, "--sequence"))
    return ref[0] if ref else None


def _print_help_and_exit() -> None:
    """Handle `--help` without `--dataset`: print the overview and the dataset list."""
    print(__doc__)
    print(
        f"datasets: {', '.join(DATASETS)}\n\nPass --dataset <name> to see that dataset's own flags."
    )
    raise SystemExit(0)


if __name__ == "__main__":
    argv = sys.argv[1:]
    name = _pop_dataset(argv)
    if name is None:
        if "-h" in argv or "--help" in argv:
            _print_help_and_exit()
        raise SystemExit(
            "--dataset is required unless --sequence is <dataset>:<name> "
            f"(datasets: {', '.join(DATASETS)})"
        )
    run_eval_main(load_eval_spec(name), argv)
