"""Trajectory ATE helpers, following DEVO's `ate_real` convention.

ATE is the translation APE between GT and estimate after a Sim3 alignment; scale is
fitted because the method is monocular. `align_window_s` restricts the fit to the first
seconds of the trajectory, so later drift is not absorbed by the alignment.
`evo` is imported lazily, so this module imports without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dapevo.evaluation.trajectory_io import read_tum_8col


def align_window_poses(timestamps, align_window_s: "float | None") -> int:
    """Number of leading poses inside `align_window_s`, for evo's `n_to_align`.

    `None` or a non-positive window means the whole trajectory (-1). Raises below 3
    poses, the minimum for a Sim3 fit.
    """
    if align_window_s is None or align_window_s <= 0:
        return -1
    t = np.asarray(timestamps, dtype=float)
    n = int(np.count_nonzero(t - t[0] <= float(align_window_s)))
    if n < 3:
        raise RuntimeError(
            f"align_window_s={align_window_s} holds only {n} pose(s), too few for a Sim3 "
            f"fit (the trajectory spans {t[-1] - t[0]:.3f} s). Use a wider window."
        )
    return n


def ape_rmse(traj_ref, traj_est, n_to_align: int = -1):
    """Translation APE of two evo trajectories after Sim3 alignment.

    `n_to_align` is the number of leading poses used for the fit; -1 uses all of them.
    Returns the evo result; the RMSE is `result.stats["rmse"]`.
    """
    import evo.main_ape as main_ape
    from evo.core.metrics import PoseRelation

    return main_ape.ape(
        traj_ref,
        traj_est,
        pose_relation=PoseRelation.translation_part,
        align=True,
        correct_scale=True,
        n_to_align=n_to_align,
    )


def evaluate_devo_ate_real(
    gt_path: Path,
    est_path: Path,
    sync_max_diff_s: float = 0.01,
    align_window_s: "float | None" = None,
):
    """Translation APE on a single sequence, DEVO `ate_real` convention.

    GT and estimate are 8-column TUM files with timestamps in µs, associated within
    `sync_max_diff_s` seconds. `align_window_s` restricts the Sim3 fit to the first
    seconds. Returns `(result, traj_ref_a, traj_est_a, evo_gt, evo_est)`; the associated
    trajectories are returned unaligned.
    """
    from evo.core import sync
    from evo.core.trajectory import PoseTrajectory3D

    gt = read_tum_8col(Path(gt_path))
    est = read_tum_8col(Path(est_path))
    tss_gt_us = gt[:, 0].copy()
    tss_est_us = est[:, 0].copy()
    if not np.all(tss_gt_us == np.sort(tss_gt_us)):
        raise ValueError(f"GT timestamps not sorted: {gt_path}")

    # TUM columns 4:8 are qx qy qz qw; evo wants wxyz.
    _WXYZ = [7, 4, 5, 6]
    evo_gt = PoseTrajectory3D(
        positions_xyz=gt[:, 1:4],
        orientations_quat_wxyz=gt[:, _WXYZ],
        timestamps=tss_gt_us / 1e6,
    )
    evo_est = PoseTrajectory3D(
        positions_xyz=est[:, 1:4],
        orientations_quat_wxyz=est[:, _WXYZ],
        timestamps=tss_est_us / 1e6,
    )

    if gt.shape == est.shape and np.array_equal(tss_gt_us, tss_est_us):
        traj_ref_a, traj_est_a = evo_gt, evo_est
    else:
        traj_ref_a, traj_est_a = sync.associate_trajectories(
            evo_gt, evo_est, max_diff=sync_max_diff_s
        )

    if len(traj_est_a.timestamps) < 2:
        raise RuntimeError(
            "Fewer than 2 estimated poses match a GT timestamp. Raise --sync_max_diff "
            f"(now {sync_max_diff_s} s) or check that both use µs."
        )

    n_align = align_window_poses(traj_est_a.timestamps, align_window_s)
    result = ape_rmse(traj_ref_a, traj_est_a, n_to_align=n_align)
    return result, traj_ref_a, traj_est_a, evo_gt, evo_est
