"""Scoring and reporting: the APE report, metrics.json, the trajectory plot and the tables.

ATE is the translation RMSE after a Sim3 alignment (scale included, since the method is
monocular), with DEVO's `ate_real` association.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dapevo.evaluation.ate import align_window_poses, evaluate_devo_ate_real
from dapevo.evaluation.output_layout import RunPaths, ensure

if TYPE_CHECKING:
    from evo.core.result import Result as APEResult
    from evo.core.trajectory import PoseTrajectory3D


def plot_trajectory(
    pred_traj,
    gt_traj=None,
    title="",
    filename="",
    align=True,
    correct_scale=True,
    plot_plane="xz",
    sync_max_diff=0.01,
    n_to_align=-1,
):
    """Plot a 2D projection of an estimated trajectory, optionally against GT. From DPVO.

    `plot_plane` picks the two world axes shown ("xy", "xz" or "yz"). Pass the run's
    `sync_max_diff` and `n_to_align` so the plot is aligned like the reported metric.
    """
    import matplotlib.pyplot as plt
    from evo.core import sync
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import plot

    assert isinstance(pred_traj, PoseTrajectory3D)

    if gt_traj is not None:
        assert isinstance(gt_traj, PoseTrajectory3D)
        gt_traj, pred_traj = sync.associate_trajectories(gt_traj, pred_traj, max_diff=sync_max_diff)

        if align:
            pred_traj.align(gt_traj, correct_scale=correct_scale, n=n_to_align)

    plot_collection = plot.PlotCollection("PlotCol")
    fig = plt.figure(figsize=(8, 8))
    plane = (plot_plane or "xz").lower()
    plot_mode = {
        "xz": plot.PlotMode.xz,
        "xy": plot.PlotMode.xy,
        "yz": plot.PlotMode.yz,
    }.get(plane, plot.PlotMode.xz)
    ax = plot.prepare_axis(fig, plot_mode)
    ax.set_title(title)
    if gt_traj is not None:
        plot.traj(ax, plot_mode, gt_traj, "--", "gray", "Ground Truth")
    plot.traj(ax, plot_mode, pred_traj, "-", "blue", "Predicted")
    if gt_traj is None:
        # evo labels lengths in meters, but an unaligned monocular trajectory has no scale.
        ax.set_xlabel(ax.get_xlabel().replace("(m)", "(arbitrary scale)"))
        ax.set_ylabel(ax.get_ylabel().replace("(m)", "(arbitrary scale)"))
    plot_collection.add_figure("traj (error)", fig)
    plot_collection.export(filename, confirm_overwrite=False)
    plt.close(fig=fig)
    print(f"Saved trajectory plot: {filename}")


def _plot_trajectory(
    traj_est, traj_ref, *, title, out_pdf, align, plot_plane, sync_max_diff, n_to_align: int = -1
) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plot_trajectory(
        traj_est,
        traj_ref,
        title=title,
        filename=str(out_pdf),
        align=align,
        correct_scale=align,
        plot_plane=plot_plane,
        sync_max_diff=sync_max_diff,
        n_to_align=n_to_align,
    )


def report_no_gt(
    est_path: Path,
    sequence: Path,
    paths: RunPaths,
    *,
    label: str,
    plot: bool,
    plot_plane: str,
    sync_max_diff: float,
) -> None:
    """Plot the estimated trajectory only (no ground truth)."""
    from evo.tools import file_interface

    print(
        "Skipping ground truth (--no_gt): no ATE, and without alignment the trajectory "
        "has an arbitrary scale."
    )
    scene_safe = re.sub(r"[^\w\-]+", "_", sequence.name)
    traj_est_only = file_interface.read_tum_trajectory_file(str(est_path))
    if plot:
        _plot_trajectory(
            traj_est_only,
            None,
            title=f"{label} {scene_safe} (no GT) [{plot_plane}]",
            out_pdf=paths.plot,
            align=False,
            plot_plane=plot_plane,
            sync_max_diff=sync_max_diff,
        )


def report_devo_ate(
    gt_path: Path,
    est_path: Path,
    sequence: Path,
    paths: RunPaths,
    *,
    label: str,
    sync_max_diff: float,
    plot: bool,
    plot_plane: str,
    write_metrics: bool = True,
    align_window_s: "float | None" = None,
):
    """Evaluate translation APE (DEVO `ate_real`); optionally write metrics and plot.

    `align_window_s` fits the Sim3 on the first seconds only (None: the whole
    trajectory); the error is measured over all of it.
    Returns `(result, traj_ref_a, traj_est_a)`.
    """
    scene_safe = re.sub(r"[^\w\-]+", "_", sequence.name)
    # The association and alignment details go to metrics.json, not the console.
    result, traj_ref_aligned, traj_est_aligned, evo_gt, evo_est = evaluate_devo_ate_real(
        gt_path, est_path, sync_max_diff, align_window_s=align_window_s
    )
    n_align = align_window_poses(traj_est_aligned.timestamps, align_window_s)
    if write_metrics:
        write_metrics_json(
            paths,
            result,
            traj_ref_aligned,
            traj_est_aligned,
            align_window_s=align_window_s,
            traj_ref_full=evo_gt,
        )

    if plot:
        _plot_trajectory(
            traj_est_aligned,
            traj_ref_aligned,
            title=f"{label} {scene_safe} (ATE: {result.stats['rmse']:.3f}) [{plot_plane}]",
            out_pdf=paths.plot,
            align=True,
            plot_plane=plot_plane,
            sync_max_diff=sync_max_diff,
            n_to_align=n_align,
        )
    return result, traj_ref_aligned, traj_est_aligned


def rotation_drift_stats(
    traj_ref_assoc: "PoseTrajectory3D",
    traj_est_assoc: "PoseTrajectory3D",
    n_to_align: int = -1,
) -> "tuple[float | None, float | None, float | None]":
    """Rotation error (rmse, mean, median) in degrees over associated poses.

    Uses the same Sim3 alignment as the ATE. A constant body-frame offset (e.g. GT given
    for the IMU, not the camera) is removed by dividing out the mean residual rotation.
    """
    import copy

    try:
        from scipy.spatial.transform import Rotation as Rot

        est = copy.deepcopy(traj_est_assoc)
        est.align(
            copy.deepcopy(traj_ref_assoc), correct_scale=True, n=n_to_align
        )  # world-frame gauge
        R_est = Rot.from_matrix(np.array([T[:3, :3] for T in est.poses_se3]))
        R_gt = Rot.from_matrix(np.array([T[:3, :3] for T in traj_ref_assoc.poses_se3]))
        resid = R_est.inv() * R_gt  # ≈ constant body-frame offset
        ang = np.degrees((resid.mean().inv() * resid).magnitude())  # drift about that offset
        return (float(np.sqrt(np.mean(ang**2))), float(np.mean(ang)), float(np.median(ang)))
    except Exception as exc:  # noqa: BLE001
        print(f"[metrics] rotation drift failed: {exc}")
        return (None, None, None)


def write_metrics_json(
    paths: RunPaths,
    result_trans: "APEResult",
    traj_ref_aligned: "PoseTrajectory3D",
    traj_est_aligned: "PoseTrajectory3D",
    *,
    align_window_s: "float | None" = None,
    traj_ref_full: "PoseTrajectory3D | None" = None,
) -> None:
    """Compute rotation drift and MPE and write metrics.json, timing and culling included.

    `traj_ref_full` is the GT trajectory before association, used for `gt_time_coverage`.
    """

    n_align = align_window_poses(traj_est_aligned.timestamps, align_window_s)
    R_rmse_deg, R_mean_deg, R_median_deg = rotation_drift_stats(
        traj_ref_aligned, traj_est_aligned, n_to_align=n_align
    )

    # MPE: mean translation error as a percent of the GT path length through the
    # associated poses, so read it together with gt_time_coverage.
    positions = traj_ref_aligned.positions_xyz
    gt_path_length = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    MPE = float(result_trans.stats["mean"] / gt_path_length * 100) if gt_path_length > 0 else None

    gt_path_length_full = None
    gt_time_coverage = None
    if traj_ref_full is not None and traj_ref_full.num_poses > 1:
        full_xyz = traj_ref_full.positions_xyz
        gt_path_length_full = float(np.sum(np.linalg.norm(np.diff(full_xyz, axis=0), axis=1)))
        full_t = np.asarray(traj_ref_full.timestamps, dtype=float)
        assoc_t = np.asarray(traj_est_aligned.timestamps, dtype=float)
        full_span = float(full_t[-1] - full_t[0])
        if full_span > 0:
            gt_time_coverage = float((assoc_t[-1] - assoc_t[0]) / full_span)

    # Timing and culling stats from the run just finished in this process.
    from dapevo.evaluation.runner import last_cull_stats, last_timing

    timing: dict = last_timing()
    cull: dict = last_cull_stats()

    metrics: dict = {
        "ATE_cm": float(result_trans.stats["rmse"] * 100),
        "trans_mean_m": float(result_trans.stats["mean"]),
        "trans_median_m": float(result_trans.stats["median"]),
        # Worst pose error; shows a diverged run whose ATE the fitted Sim3 scale hides.
        "trans_max_m": float(result_trans.stats["max"]),
        "MPE_pct": MPE,
        "R_rmse_deg": R_rmse_deg,
        "R_mean_deg": R_mean_deg,
        "R_median_deg": R_median_deg,
        "n_poses_associated": int(len(traj_est_aligned.timestamps)),
        "gt_path_length_m": gt_path_length,
        "gt_path_length_full_m": gt_path_length_full,
        "gt_time_coverage": gt_time_coverage,
        "align_window_s": float(align_window_s) if align_window_s else None,
        "n_poses_aligned": int(len(traj_est_aligned.timestamps)) if n_align < 0 else n_align,
        **timing,
        **cull,
    }

    metrics_path = ensure(paths.metrics)
    with open(metrics_path, "w") as _f:
        json.dump(metrics, _f, indent=2)

    # The metrics themselves are printed in the run's `[OK]` line and the summary
    # table; only a partial GT coverage, which they do not show, is reported here.
    if gt_time_coverage is not None and gt_time_coverage < 0.95:
        print(
            f"[metrics] WARNING: the estimate covers only {gt_time_coverage * 100:.1f}% of "
            "the GT time span; ATE and MPE describe that part only."
        )


# Per-trial metric columns read from metrics.json.
DEFAULT_METRIC_COLS = [
    "ATE_cm",
    "MPE_pct",
    "R_rmse_deg",
    "fps_mean",
    "fps_median",
    "fps_min",
    "trans_mean_m",
    "trans_median_m",
    # Worst pose error; separates a diverged run from a drifting one.
    "trans_max_m",
    "R_mean_deg",
    "R_median_deg",
    "n_poses_associated",
    "gt_time_coverage",
    "align_window_s",
    "gt_path_length_m",
    "total_time_s",
    # Per-component CUDA timing (only populated with --profile_timing).
    "patchify_ms_mean_ms",
    "corr_ms_mean_ms",
    "update_op_ms_mean_ms",
    "ba_ms_mean_ms",
    "keyframe_ms_mean_ms",
    "everything_else_ms",
]


def read_metrics(paths) -> dict[str, Any]:
    """Read a finished run's `metrics.json` (`{}` if missing).

    Accepts a `RunPaths` or a path to the file.
    """
    metrics_path = Path(getattr(paths, "metrics", paths))
    if not metrics_path.is_file():
        return {}
    with open(metrics_path) as f:
        return json.load(f)


def fmt(val: Any, decimals: int = 4) -> str:
    """Format a metric for console output (`n/a` for None, str fallback)."""
    if val is None:
        return "n/a"
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def aggregate(rows: list[dict], metric_cols: list[str]) -> dict[str, Any]:
    """Median / mean / std over trials for each numeric metric column."""
    agg: dict[str, Any] = {}
    for col in metric_cols:
        vals = [r[col] for r in rows if r.get(col) is not None]
        if vals:
            agg[f"{col}_median"] = float(np.median(vals))
            agg[f"{col}_mean"] = float(np.mean(vals))
            agg[f"{col}_std"] = float(np.std(vals))
        else:
            agg[f"{col}_median"] = None
            agg[f"{col}_mean"] = None
            agg[f"{col}_std"] = None
    return agg


def write_csv(path: Path, rows: list[dict], metric_cols: list[str], include_agg: bool) -> None:
    """Write result rows to CSV; optionally append MEAN / MEDIAN / STD summary rows."""
    fieldnames = ["model", "sequence", "trial", "run_id", "success"] + metric_cols + ["output_dir"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

        if include_agg and rows:
            agg = aggregate(rows, metric_cols)
            for stat in ("mean", "median", "std"):
                summary_row: dict[str, Any] = {
                    "model": rows[0]["model"],
                    "sequence": rows[0]["sequence"],
                    "trial": stat.upper(),
                    "run_id": "",
                    "success": all(r["success"] for r in rows) if stat == "mean" else "",
                    "output_dir": "",
                }
                for col in metric_cols:
                    summary_row[col] = agg.get(f"{col}_{stat}")
                writer.writerow(summary_row)


def format_row(row: dict[str, Any]) -> str:
    """One-line per-trial status for the console."""
    return (
        f"ATE={fmt(row.get('ATE_cm'))} cm | "
        f"MPE={fmt(row.get('MPE_pct'))} % | "
        f"R_rmse={fmt(row.get('R_rmse_deg'))} deg | "
        f"fps={fmt(row.get('fps_mean'), 1)}"
    )


def write_split_reports(
    all_rows: list[dict[str, Any]], summary_path: Path, vox_desc: str = ""
) -> None:
    """Write `results.csv` per (model, sequence), with aggregate rows, and the summary table."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in all_rows:
        groups[(row["model"], row["sequence"])].append(row)

    for trial_rows in groups.values():
        trial_rows.sort(key=lambda r: r["trial"])
        local_csv = ensure(Path(trial_rows[0]["output_dir"]) / "results.csv")
        write_csv(local_csv, trial_rows, DEFAULT_METRIC_COLS, include_agg=True)

    if all_rows:
        all_rows.sort(key=lambda r: (r["model"], r["sequence"], r["trial"]))
        write_summary_table(all_rows, summary_path, vox_desc)


def write_summary_table(all_rows: list[dict], out_path: Path, vox_desc: str = "") -> None:
    """Print a per-(model, sequence) ATE table and save it to `out_path`.

    ATE is translation RMSE in cm, mean±std over trials. A per-model `ALL` row
    averages over that model's sequences.
    """

    def cell(val: Any, d: int = 2) -> str:
        return fmt(val, d) if val is not None else "n/a"

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in all_rows:
        groups[(row["model"], row["sequence"])].append(row)

    # Widen the name columns so long names are never truncated.
    w_model = max(22, *(len(m) for m, _ in groups)) if groups else 22
    w_seq = max(26, *(len(s) for _, s in groups)) if groups else 26

    head = (
        f"{'model':<{w_model}} {'sequence':<{w_seq}} {'n':>3} {'ok':>3} "
        f"{'ATE cm (mean±std)':>20} {'MPE %':>8} {'R deg':>7} {'fps':>6}"
    )
    sep = "-" * len(head)
    title = "SUMMARY  (ATE = translation RMSE, cm, DEVO convention)"
    # State the Sim3 alignment window, since the error columns depend on it.
    windows = {r.get("align_window_s") for r in all_rows}
    if len(windows) == 1:
        w = windows.pop()
        title += f"  |  Sim3 alignment: {'whole trajectory' if not w else f'first {w:g}s'}"
    elif windows:
        title += "  |  Sim3 alignment: MIXED across rows (see results.csv)"
    if vox_desc:
        title += f"  |  voxelization: {vox_desc}"
    lines = [title, sep, head, sep]

    per_model: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for model, seq in sorted(groups):
        rows = groups[(model, seq)]
        agg = aggregate(rows, DEFAULT_METRIC_COLS)
        ate_m, ate_s = agg.get("ATE_cm_mean"), agg.get("ATE_cm_std")
        n_ok = sum(1 for r in rows if r.get("success"))
        ate_str = f"{cell(ate_m)}±{cell(ate_s)}" if ate_m is not None else "n/a"
        lines.append(
            f"{model:<{w_model}} {seq:<{w_seq}} {len(rows):>3} {n_ok:>3} {ate_str:>20} "
            f"{cell(agg.get('MPE_pct_mean'), 3):>8} {cell(agg.get('R_rmse_deg_mean')):>7} "
            f"{cell(agg.get('fps_mean_mean'), 1):>6}"
        )
        if ate_m is not None:
            per_model[model]["ATE"].append(ate_m)
        for key, col in (
            ("MPE", "MPE_pct_mean"),
            ("R", "R_rmse_deg_mean"),
            ("fps", "fps_mean_mean"),
        ):
            v = agg.get(col)
            if v is not None:
                per_model[model][key].append(v)

    def mean(vals):
        return float(np.mean(vals)) if vals else None

    if per_model:
        lines.append(sep)
        for model in sorted(per_model):
            m = per_model[model]
            label = f"ALL ({len(m['ATE'])} seq)"
            lines.append(
                f"{model:<{w_model}} {label:<{w_seq}} {'':>3} {'':>3} "
                f"{cell(mean(m['ATE'])):>20} {cell(mean(m['MPE']), 3):>8} "
                f"{cell(mean(m['R'])):>7} {cell(mean(m['fps']), 1):>6}"
            )

    table = "\n".join(lines)
    print("\n" + table)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table + "\n", encoding="utf-8")
    print(f"\nSummary saved to {out_path}")
