"""Run one preprocessing job per sequence, in parallel.

Each job is a subprocess, so a crash in one sequence does not take the batch down.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "preprocess.py"


def add_batch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--split",
        type=Path,
        default=None,
        help="File of sequence paths or '<family>:<name>' refs, one per line "
        "('#' comments allowed).",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Dataset root to find the sequences under (default: the family root in roots.yaml).",
    )
    p.add_argument(
        "--out_root",
        type=Path,
        default=None,
        help="Write each sequence under this directory instead of in place.",
    )
    p.add_argument("--workers", type=int, default=1, help="Parallel sequences.")
    p.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Restrict to sequences whose name contains one of these.",
    )
    p.add_argument("--dry_run", action="store_true", help="List the work and exit.")


def _root(spec, args) -> Path:
    if args.root is not None:
        return Path(args.root)
    from dapevo.datasets.paths import family_root

    return Path(family_root(spec.key))


def _entries(spec, args) -> List[Path]:
    if args.split:
        from dapevo.datasets.paths import parse_ref, sequence_dir

        # An entry is a `family:name` ref, an absolute path, or a path under the dataset root.
        out: List[Path] = []
        for line in Path(args.split).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            ref = parse_ref(line)
            if ref:
                out.append(Path(sequence_dir(*ref)))
            else:
                out.append(Path(line) if Path(line).is_absolute() else _root(spec, args) / line)
        return out

    root = _root(spec, args)
    if spec.discover is None:
        raise SystemExit(f"{spec.key} cannot list its sequences; pass --sequence or --split")
    return list(spec.discover(Path(root)))


def _done_marker(spec, args) -> str:
    return spec.optional_stages.get(args.stage, spec.done_marker)


def _is_done(spec, args, out_dir: Path) -> bool:
    return any(out_dir.glob(_done_marker(spec, args)))


def _worker_argv(spec, args, seq: Path, out_dir: Path) -> List[str]:
    argv = [
        sys.executable,
        str(_SCRIPT),
        "--dataset",
        spec.key,
        "--sequence",
        str(seq),
        "--out_dir",
        str(out_dir),
        "--nbins",
        str(args.nbins),
        "--device",
        str(args.device),
        "--progress_every",
        str(args.progress_every),
    ]
    if args.overwrite:
        argv += ["--overwrite"]
    if args.stage:
        argv += ["--stage", args.stage]
    return argv


def run_batch(spec, args, _run_one: Callable) -> None:
    """Preprocess every selected sequence, one subprocess at a time per worker."""
    entries = [
        e for e in _entries(spec, args) if not args.only or any(k in str(e) for k in args.only)
    ]
    if not entries:
        raise SystemExit(f"no sequences selected from {args.split or _root(spec, args)}")
    jobs = []
    for seq in entries:
        if args.out_root:
            out_dir = Path(args.out_root) / spec.out_name(seq)
        else:
            out_dir = spec.default_out_dir(seq)
        if _is_done(spec, args, out_dir) and not args.overwrite:
            print(f"[skip] {seq.name} (already has {_done_marker(spec, args)})")
            continue
        jobs.append((seq, out_dir))

    print(f"{len(jobs)} sequence(s) to preprocess ({len(entries) - len(jobs)} already done)")
    if args.dry_run:
        for seq, out_dir in jobs:
            print(f"  {seq}  ->  {out_dir}")
        return

    def _run(job):
        seq, out_dir = job
        r = subprocess.run(_worker_argv(spec, args, seq, out_dir), capture_output=True, text=True)
        ok = r.returncode == 0
        return seq.name, ok, "" if ok else (r.stderr + r.stdout).strip()[-800:]

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        results = list(pool.map(_run, jobs))

    failed = [(n, err) for n, ok, err in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} succeeded")
    for name, err in failed:
        print(f"\n[FAILED] {name}\n{err}")
    if failed:
        raise SystemExit(1)
