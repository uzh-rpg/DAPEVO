"""`--align_window_s`: a Sim3 fitted on the first N seconds, error measured over all poses."""

from __future__ import annotations

import numpy as np
import pytest

from dapevo.evaluation.ate import align_window_poses, ape_rmse


def _traj(positions: np.ndarray, timestamps: np.ndarray):
    from evo.core.trajectory import PoseTrajectory3D

    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(positions), 1))
    return PoseTrajectory3D(
        positions_xyz=positions, orientations_quat_wxyz=quats, timestamps=timestamps
    )


def _drifting_pair(n: int = 500, hz: float = 50.0):
    """GT circle and an estimate with radial drift, pushed through a known Sim3."""
    t = np.arange(n) / hz
    ang = 2 * np.pi * t / t[-1]
    gt = np.stack([np.cos(ang), np.sin(ang), 0.05 * t], axis=1)

    drift = 0.02 * (t / t[-1]) ** 2  # 2 cm by the end, quadratic in time
    est = gt * (1.0 + drift[:, None])
    yaw = 0.7
    R = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    est = 0.4 * (R @ est.T).T + np.array([3.0, -1.0, 0.5])
    return _traj(gt, t), _traj(est, t)


def test_align_window_poses_counts_the_leading_poses():
    t = np.arange(0.0, 10.0, 0.1)  # 100 poses, 10 s
    assert align_window_poses(t, None) == -1
    assert align_window_poses(t, 0.0) == -1  # non-positive means "whole trajectory"
    assert align_window_poses(t, 5.0) == 51  # t = 0.0 .. 5.0 inclusive
    assert align_window_poses(t, 100.0) == len(t)


def test_align_window_poses_is_relative_to_the_first_timestamp():
    """The window starts at t[0], so epoch and sequence-relative timestamps agree."""
    t = 1_700_000_000.0 + np.arange(0.0, 10.0, 0.1)
    assert align_window_poses(t, 5.0) == 51


def test_align_window_poses_rejects_a_degenerate_window():
    """Fewer than three poses raises instead of returning a meaningless fit."""
    t = np.array([0.0, 0.5, 1.0, 8.0, 9.0])
    with pytest.raises(RuntimeError, match="too few for a Sim3 fit"):
        align_window_poses(t, 0.6)  # 2 poses
    assert align_window_poses(t, 1.0) == 3  # 3 is the minimum that fits


def test_windowed_alignment_can_only_raise_the_rmse():
    """The global fit minimizes the RMSE, so no window can beat it."""
    ref, est = _drifting_pair()
    n5 = align_window_poses(est.timestamps, 5.0)

    full = ape_rmse(ref, est).stats
    windowed = ape_rmse(ref, est, n_to_align=n5).stats

    assert windowed["rmse"] > full["rmse"]
    assert windowed["mean"] > full["mean"]  # holds here: the error is pure drift


def test_an_outlier_outside_the_window_cannot_move_the_other_poses():
    """A glitch outside the window leaves every other pose's windowed error unchanged."""
    ref, est = _drifting_pair()
    n5 = align_window_poses(est.timestamps, 5.0)
    # 90% along a 10 s timeline, well past the 5 s window.
    at = int(0.9 * len(np.asarray(est.positions_xyz)))
    assert at > n5

    xyz = np.array(est.positions_xyz, copy=True)
    xyz[at : at + 3] += 60.0  # the glitch
    spiked = _traj(xyz, ref.timestamps)

    clean = np.ones(len(xyz), dtype=bool)
    clean[at : at + 3] = False

    def clean_err(traj, n):
        return ape_rmse(ref, traj, n_to_align=n).np_arrays["error_array"][clean]

    # Windowed: unchanged on every pose outside the glitch.
    np.testing.assert_allclose(clean_err(spiked, n5), clean_err(est, n5), atol=1e-12)
    # Global: the same glitch contaminates them all.
    assert clean_err(spiked, -1).mean() > 10 * clean_err(est, -1).mean()


def test_a_drift_free_estimate_scores_zero_under_either_window():
    """An estimate that differs from GT only by a Sim3 scores zero under either fit."""
    ref, _ = _drifting_pair()
    xyz = np.asarray(ref.positions_xyz)
    yaw = -0.3
    R = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    est = _traj(2.5 * (R @ xyz.T).T + np.array([-4.0, 7.0, 1.0]), ref.timestamps)

    n5 = align_window_poses(est.timestamps, 5.0)
    assert ape_rmse(ref, est, n_to_align=n5).stats["rmse"] < 1e-6
    assert ape_rmse(ref, est).stats["rmse"] < 1e-6
