"""Preprocess a dataset into the layout DAPEVO evaluates and trains from.

    python scripts/preprocess.py --dataset uzh_fpv_davis --workers 4
    python scripts/preprocess.py --dataset tartan --sequence <seq_dir> --out_dir <out_dir>

Each dataset declares its stages; the default runs all of them in order and `--stage`
runs one (`tartan_competition` has no default: pass `--stage voxelize` or
`--stage decompress_events`). Without `--sequence` or `--split <file>`, every sequence
of the dataset is processed, `--workers N` of them in parallel.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

from dapevo.datasets.registry import DATASETS, load_preprocess_spec
from dapevo.preprocess.batch import add_batch_args, run_batch
from dapevo.preprocess.stages import STAGES

_DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_parser(spec) -> argparse.ArgumentParser:
    """Shared preprocessing flags plus the batch flags and any the dataset adds."""
    p = argparse.ArgumentParser(
        description=f"Preprocess {spec.label}.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dataset", required=True, choices=list(DATASETS), help="Dataset to preprocess."
    )
    p.add_argument("--sequence", type=Path, help="One source sequence directory.")
    p.add_argument(
        "--out_dir", type=Path, help="Scene root to write. Default: the sequence itself."
    )
    p.add_argument(
        "--stage",
        choices=list(spec.stages) + list(spec.optional_stages),
        default=None,
        help=f"Run one stage (default: all of {list(spec.stages)}).",
    )

    p.add_argument("--nbins", type=int, default=5, help="Temporal bins per voxel.")
    p.add_argument(
        "--device", type=str, default=_DEFAULT_DEVICE, help="Device used for voxelization."
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite voxels that already exist (the run is resumable without it).",
    )
    p.add_argument(
        "--progress_every", type=int, default=50, help="Print progress every N frames (0 = never)."
    )

    add_batch_args(p)
    if spec.add_args:
        spec.add_args(p)
    return p


def run_one(spec, args, seq: Path, out_dir: Path) -> None:
    """Run the selected stages on one sequence, writing into `out_dir`."""
    stages = (args.stage,) if args.stage else spec.stages
    for name in stages:
        impl = spec.stage_impls.get(name) or STAGES.get(name)
        if impl is None:
            raise SystemExit(f"{spec.key}: no implementation for stage {name!r}")
        impl(spec, args, seq, out_dir)


def main() -> None:
    """Resolve `--dataset` first, since the parser's flags depend on its spec."""
    dataset = None
    for i, a in enumerate(sys.argv):
        if a == "--dataset" and i + 1 < len(sys.argv):
            dataset = sys.argv[i + 1]
        elif a.startswith("--dataset="):
            dataset = a.split("=", 1)[1]
    if dataset is None:
        # Without a dataset there is no parser; print the overview for --help.
        if {"-h", "--help"} & set(sys.argv):
            print(__doc__)
            print(
                f"datasets: {', '.join(DATASETS)}\n\n"
                "Pass --dataset <name> to see that dataset's own flags."
            )
            raise SystemExit(0)
        raise SystemExit(f"--dataset is required (one of: {', '.join(DATASETS)})")

    spec = load_preprocess_spec(dataset)
    args = build_parser(spec).parse_args()
    if args.stage is None and not spec.stages:
        raise SystemExit(
            f"{spec.label}: choose what to build, --stage "
            + " or --stage ".join(spec.optional_stages)
        )

    if args.sequence is None:
        run_batch(spec, args, run_one)
        return

    # Usually a directory, but MVSEC names a sequence by its published HDF5 file.
    seq = args.sequence.resolve()
    if not seq.exists():
        raise FileNotFoundError(f"--sequence does not exist: {seq}")
    out_dir = (args.out_dir or spec.default_out_dir(seq)).resolve()
    if out_dir.is_file():
        raise SystemExit(f"{out_dir} is a file, not a directory: pass --out_dir <dir>.")
    run_one(spec, args, seq, out_dir)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_grad_enabled(False)
    main()
