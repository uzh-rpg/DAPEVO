"""The driver behind `scripts/evaluate.py`: one sequence, or a whole split.

`run_one` runs and scores one sequence; `evaluate_split` runs every (model, sequence,
trial) of a split in this process, so the network is built and compiled once.
Dataset-specific behavior comes from a `DatasetEvalSpec`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dapevo.config import arch_has_events
from dapevo.datasets.spec import SequenceInputs
from dapevo.evaluation.cli import parse_eval_args
from dapevo.evaluation.output_layout import (
    OUTPUTS_ROOT,
    RunPaths,
    model_rel_from_config,
    new_summary_path,
    resolve_output_dir,
    sequence_output_dir,
    voxelization_desc,
    voxelization_tag,
)
from dapevo.evaluation.reporting import (
    DEFAULT_METRIC_COLS,
    format_row,
    read_metrics,
    report_devo_ate,
    report_no_gt,
    write_split_reports,
    write_summary_table,
)


def read_split(path: "str | Path") -> list[Path]:
    """Read a split file of `<family>:<name>` references, one per line, as `Path` objects.

    `#` comments and blank lines are skipped.
    """
    from dapevo.datasets.paths import parse_ref

    out: list[Path] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        if parse_ref(s) is None and not Path(s).is_absolute():
            raise ValueError(
                f"{path}: entry {s!r} is neither a '<family>:<name>' reference nor an "
                f"absolute path. The names a family declares are in "
                f"configs/datasets/<family>.yaml."
            )
        out.append(Path(s))
    return out


def default_evaluate(args, spec, sequence: Path, paths, est_path: "Path | None") -> None:
    """Score a trajectory: resolve GT via `spec.resolve_gt` and report translation APE.

    With `--no_gt` only the estimate is plotted.
    """
    if est_path is None or not Path(est_path).is_file():
        raise FileNotFoundError(f"Estimated trajectory not found: {est_path}")

    model_cfg = getattr(args, "model_config", None)
    label = model_rel_from_config(model_cfg) if model_cfg else spec.label
    report_kw = dict(
        label=label,
        plot=args.plot,
        plot_plane=args.plot_plane,
        sync_max_diff=args.sync_max_diff,
    )
    if args.no_gt:
        report_no_gt(Path(est_path), sequence, paths, **report_kw)
        return
    gt_path = spec.resolve_gt(args, sequence)
    report_devo_ate(
        gt_path,
        Path(est_path),
        sequence,
        paths,
        write_metrics=True,
        align_window_s=getattr(args, "align_window_s", None),
        **report_kw,
    )


def run_one(args, spec, *, write_summary: bool = True) -> dict[str, Any]:
    """Run and score one sequence; return its `metrics.json` dict.

    `write_summary=False` skips the one-run summary table: a split writes one for all
    its runs instead.
    """
    from dapevo.evaluation.runner import run_single_sequence

    # `prepare` fills in the rest; it opens the raw-event file only if events are needed.
    args.inputs = SequenceInputs(
        needs_events=arch_has_events(getattr(args, "arch", None)),
        event_source_factory=spec.event_source_factory,
        training_window_ms=spec.training_window_ms,
    )
    if spec.prepare is not None:
        spec.prepare(args)
    sequence, paths = resolve_output_dir(args, spec.key)

    if not args.checkpoint:
        raise ValueError(
            "No checkpoint: set `checkpoint` in the model config or pass --checkpoint."
        )
    est_path = run_single_sequence(args, paths)

    default_evaluate(args, spec, sequence, paths, est_path)

    # Recorded per run, since only the run knows whether it read prevoxelized voxels.
    metrics = read_metrics(paths)
    if metrics:
        metrics["voxelization"] = voxelization_desc(args)
        Path(paths.metrics).write_text(json.dumps(metrics, indent=2))

    # Summary table for the single run; skipped without GT, where only fps is known.
    if args.no_gt or not write_summary:
        return metrics
    model_stem = Path(args.model_config).stem if getattr(args, "model_config", None) else "model"
    row = {
        "model": model_stem,
        "sequence": paths.seq_dir.name,
        "trial": 1,
        "run_id": paths.run_id,
        "success": True,
    }
    for col in DEFAULT_METRIC_COLS:
        row[col] = metrics.get(col)
    # seq_dir is outputs/<dataset>/[<vox_tag>/]<model>/<sequence>.
    summary = new_summary_path(paths.seq_dir.parents[1] / "summaries")
    write_summary_table([row], summary, voxelization_desc(args))
    return metrics


def _strip_split_flags(argv: list[str]) -> list[str]:
    """`argv` without the flags that describe the split or that each job sets itself."""
    mini = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in (
        "--split",
        "--trials",
        "--output_root",
        "--model_config",
        "--sequence",
        "--run_id",
    ):
        mini.add_argument(flag)
    for flag in ("--sequences", "--model_configs"):
        mini.add_argument(flag, nargs="+")
    mini.add_argument("--continue_on_error", action=argparse.BooleanOptionalAction)
    return mini.parse_known_args(argv)[1]


def _dataset_dir_name(spec, entries: "list[Path]") -> str:
    """`outputs/<dataset>/` folder name for a split's summary, from the entries' family.

    Falls back to `spec.key` when no entry is a registry reference.
    """
    from dapevo.datasets.paths import parse_ref

    for entry in entries:
        ref = parse_ref(str(entry))
        if ref is not None:
            return ref[0]
    return spec.key


def _split_entries(args, spec) -> list[Path]:
    """The sequences to evaluate: from --split, --sequences, or a single --sequence."""
    if args.split:
        return read_split(args.split)
    if getattr(args, "sequences", None):
        return [Path(s) for s in args.sequences]
    if getattr(args, "sequence_ref", None):
        return [Path(args.sequence_ref)]
    raise ValueError("Split mode needs --split, --sequences, or --sequence.")


def _run_jobs(jobs, spec, *, continue_on_error: bool):
    """Run the jobs one after another in this process; return `(rows, failures)`."""
    all_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for k, job in enumerate(jobs, 1):
        tag = job["tag"]
        paths = job["paths"]
        # The run's output directory and id follow on the `[output]` line.
        print(f"\n[{k}/{len(jobs)}] {tag}")
        row: dict[str, Any] = dict(job["row"])
        try:
            worker_args = parse_eval_args(spec, job["argv"])
            worker_args.output_dir = paths.seq_dir
            metrics = run_one(worker_args, spec, write_summary=False)
            row["success"] = True
            for col in DEFAULT_METRIC_COLS:
                row[col] = metrics.get(col)
            row["voxelization"] = metrics.get("voxelization")
            print(f"[OK] {tag} | {format_row(row)}")
        except Exception as exc:  # noqa: BLE001
            row["success"] = False
            failures.append(f"FAILED: {tag}: {exc}")
            print(f"[FAILED] {tag}: {exc}", file=sys.stderr)
            if not continue_on_error:
                raise
        all_rows.append(row)
    return all_rows, failures


def evaluate_split(args, spec, argv: list[str]) -> None:
    """Evaluate every (model, sequence, trial) for `spec` and aggregate to CSV.

    `argv` is the command line `args` was parsed from; each job re-parses it with its
    own model config and sequence.
    """
    entries = _split_entries(args, spec)
    # Non-default event settings add a directory level (e.g. events_x4_med).
    vox_tag = voxelization_tag(args) if spec.event_source_factory is not None else ""
    model_configs = [Path(m) for m in (args.model_configs or [args.model_config])]
    if not entries:
        raise ValueError("No sequences to evaluate (empty split).")

    output_root = Path(args.output_root).resolve() if args.output_root else OUTPUTS_ROOT
    cli_argv = _strip_split_flags(argv)

    jobs: list[dict[str, Any]] = []
    for mi, model_cfg in enumerate(model_configs):
        for si, entry in enumerate(entries):
            # Trials share the directory and are told apart by run id.
            seq_dir = sequence_output_dir(
                spec.key, model_cfg, entry, vox_tag=vox_tag, root=output_root
            )
            # Run ids are reserved up front, so the trials of one sequence never collide.
            reserved: list[str] = []
            for trial in range(1, args.trials + 1):
                paths = RunPaths.create(seq_dir, taken=reserved)
                reserved.append(paths.run_id)
                jobs.append(
                    {
                        "argv": (
                            ["--model_config", str(model_cfg)]
                            + spec.entry_to_argv(entry)
                            + ["--run_id", paths.run_id]
                            + cli_argv
                        ),
                        "paths": paths,
                        "order": (mi, trial, si),
                        "tag": f"{model_cfg.stem} | {entry.stem} | trial {trial}",
                        "row": {
                            "model": model_cfg.stem,
                            # The output directory name, so reports match the layout.
                            "sequence": seq_dir.name,
                            "trial": trial,
                            "run_id": paths.run_id,
                            "output_dir": str(seq_dir),
                        },
                    }
                )

    # Model-major, so each model's network is built once; within a model, the whole
    # split for one trial before the next trial.
    jobs.sort(key=lambda j: j["order"])
    print(
        f"Models: {len(model_configs)}  Sequences: {len(entries)}  "
        f"Trials: {args.trials}  Runs: {len(jobs)}"
    )

    all_rows, failures = _run_jobs(jobs, spec, continue_on_error=args.continue_on_error)

    # Beside the model directories: outputs/<dataset>/[<vox_tag>/]summaries/.
    summary_path = new_summary_path(
        output_root / _dataset_dir_name(spec, entries) / vox_tag / "summaries"
    )
    descs = sorted({r["voxelization"] for r in all_rows if r.get("voxelization")})
    vox_desc = (
        (descs[0] if len(descs) == 1 else "mixed: " + ", ".join(descs))
        if descs
        else voxelization_desc(args)
    )
    write_split_reports(all_rows, summary_path, vox_desc)
    print()
    if failures:
        print(f"Completed with {len(failures)} failure(s):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All runs completed successfully.")


def _is_split_run(args) -> bool:
    """True when the split driver should be used instead of a single run."""
    return bool(args.split or args.sequences or args.model_configs or args.trials > 1)


def _all_sequences(spec) -> list[str]:
    """Every sequence in the dataset's config, for a run that names none."""
    from dapevo.datasets.paths import known_families, sequences

    if spec.key not in known_families():
        raise ValueError(
            f"--dataset {spec.key or spec.name} has no sequence list; pass --sequence."
        )
    return [f"{spec.key}:{name}" for name in sequences(spec.key)]


def run_eval_main(spec, argv: "list[str] | None" = None) -> None:
    """Entry point of `scripts/evaluate.py`: one sequence, or a split."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_eval_args(spec, argv)
    if args.sequence is None and not args.split and not args.sequences:
        args.sequences = _all_sequences(spec)
    if _is_split_run(args):
        evaluate_split(args, spec, argv)
    else:
        run_one(args, spec)
