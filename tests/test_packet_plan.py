"""Packet planning (`dapevo/stream/packet_plan.py`): stride, rate multiplier, event
windows, `--fill_missing_rgb` and the two grids. CPU-only.
"""

import numpy as np
import pytest

from dapevo.stream.packet_plan import (
    frames_at,
    keeps_rgb,
    median_dt_us,
    plan_packets,
    plan_warnings,
    stored_voxels_for,
    subdivided_grid,
    upsampled_grid,
)

T = 100_004.0  # camera period, µs


def _uniform(n, t0=1_000_000.0, step=T):
    return t0 + step * np.arange(n, dtype=np.float64)


# --- the plan, step by step ---


def test_stride_alone_drops_frames_and_widens_the_windows():
    """N frames at stride 2 give N/2 packets, one frame interval x2 apart."""
    plan = plan_packets(_uniform(12), rgb_stride=2)
    assert plan.frame.tolist() == [0, 2, 4, 6, 8, 10]
    assert np.allclose(plan.times_us, _uniform(12)[::2])
    assert plan.window_us == pytest.approx(2 * T)


@pytest.mark.parametrize("k,m", [(2, 2), (2, 4), (3, 3), (3, 1), (1, 2)])
def test_the_multiplier_puts_m_equally_spaced_packets_per_kept_interval(k, m):
    tss = _uniform(13)
    plan = plan_packets(tss, rgb_stride=k, event_rate_mult=m)
    kept = list(range(0, 13, k))
    assert len(plan.times_us) == (len(kept) - 1) * m + 1
    assert plan.frame[plan.frame >= 0].tolist() == kept
    assert np.allclose(np.diff(plan.times_us), k * T / m)  # equally spaced
    assert plan.window_us == pytest.approx(k * T / m)  # the windows tile it


def test_stride_k_times_k_keeps_the_events_at_the_camera_rate():
    """--rgb_stride K --event_rate_mult K: every frame time, RGB on one packet in K."""
    tss = _uniform(13)
    plan = plan_packets(tss, rgb_stride=3, event_rate_mult=3)
    assert np.allclose(plan.times_us, tss)
    assert plan.frame.tolist() == [i if i % 3 == 0 else -1 for i in range(13)]


def test_equal_spacing_ignores_where_the_skipped_frames_were():
    """Event-only packets are equally spaced between kept frames, not on skipped frames."""
    tss = np.array([0.0, 30_000.0, 70_000.0, 100_000.0, 133_000.0])
    plan = plan_packets(tss, rgb_stride=2, event_rate_mult=2)
    assert plan.times_us.tolist() == [0.0, 35_000.0, 70_000.0, 101_500.0, 133_000.0]
    assert plan.frame.tolist() == [0, -1, 2, -1, 4]


def test_rgb_packets_are_timed_by_their_frame():
    rng = np.random.default_rng(0)
    tss = np.cumsum(rng.uniform(24_000.0, 46_000.0, size=50))
    plan = plan_packets(tss, rgb_stride=3, event_rate_mult=2)
    has = plan.frame >= 0
    assert np.array_equal(plan.times_us[has], tss[plan.frame[has]])


def test_phase_picks_which_frames_are_kept():
    assert plan_packets(_uniform(9), rgb_stride=3, rgb_phase=1).frame.tolist() == [2, 5, 8]


@pytest.mark.parametrize(
    "stride,phase,expected",
    [
        (1, 0, [0, 1, 2, 3, 4, 5]),
        (2, 0, [0, 2, 4]),
        (3, 0, [0, 3]),
        (3, 1, [2, 5]),
        (3, 2, [1, 4]),
        (3, 3, [0, 3]),  # phase wraps into [0, stride)
    ],
)
def test_which_frames_are_kept(stride, phase, expected):
    assert [i for i in range(6) if keeps_rgb(i, stride, phase)] == expected


def test_rate_is_a_property_of_the_stride_alone():
    """Every phase keeps the same number of frames."""
    counts = {sum(keeps_rgb(i, 4, p) for i in range(400)) for p in range(4)}
    assert len(counts) == 1, f"phase changed the RGB rate: {counts}"


def test_event_window_rgb_keeps_the_camera_frame_interval():
    """Stride K, multiplier 1: 'rgb' keeps the training window instead of K times it."""
    plan = plan_packets(_uniform(13), rgb_stride=3, event_window="rgb")
    assert plan.window_us == pytest.approx(T)
    assert len(plan.times_us) == 5


def test_event_dt_ms_overrides_both_window_rules():
    for window in ("packets", "rgb"):
        plan = plan_packets(_uniform(9), rgb_stride=2, event_window=window, event_dt_ms=25.0)
        assert plan.window_us == 25_000.0


def test_windows_are_centred_on_the_packets_and_tile_the_timeline():
    plan = plan_packets(_uniform(5), event_rate_mult=2)
    windows = plan.windows()
    for (label, t0, t1), t in zip(windows, plan.times_us):
        assert label == t
        assert t0 == pytest.approx(t - plan.window_us / 2)
        assert t1 == pytest.approx(t + plan.window_us / 2)
    assert np.allclose([w[2] for w in windows[:-1]], [w[1] for w in windows[1:]])


def test_bad_settings_raise():
    with pytest.raises(ValueError, match="rgb_stride"):
        plan_packets(_uniform(5), rgb_stride=0)
    with pytest.raises(ValueError, match="event_rate_mult"):
        plan_packets(_uniform(5), event_rate_mult=0)
    with pytest.raises(ValueError, match="event_window"):
        plan_packets(_uniform(5), event_window="median")


def test_the_summary_reports_both_rates_and_the_window():
    line = plan_packets(_uniform(13, step=33_333.3), rgb_stride=3, event_rate_mult=3).summary()
    assert "RGB mean 10.0 Hz" in line and "events mean 30.0 Hz" in line and "33.3 ms" in line


# --- --fill_missing_rgb ---


def test_fill_turns_dropped_frames_into_event_only_packets():
    tss = np.delete(_uniform(12), [4, 5])
    plan = plan_packets(tss, fill_missing_rgb=True)
    assert plan.frame.tolist() == [0, 1, 2, 3, -1, -1, 4, 5, 6, 7, 8, 9]
    assert np.allclose(np.diff(plan.times_us), T)
    assert plan.window_us == pytest.approx(T)  # no wider window over the gap


def test_fill_with_a_multiplier_fills_at_the_finer_step():
    tss = np.delete(_uniform(8), [3])
    plan = plan_packets(tss, fill_missing_rgb=True, event_rate_mult=2)
    assert np.allclose(np.diff(plan.times_us), T / 2)
    assert int((plan.frame >= 0).sum()) == 7


def test_fill_needs_stride_one():
    with pytest.raises(ValueError, match="rgb_stride 1"):
        plan_packets(_uniform(12), rgb_stride=2, fill_missing_rgb=True)


def test_fill_needs_regularly_spaced_frames():
    rng = np.random.default_rng(1)
    tss = np.cumsum(rng.uniform(24_000.0, 46_000.0, size=50))
    with pytest.raises(ValueError, match="not on one uniform grid"):
        plan_packets(tss, fill_missing_rgb=True)


# --- warnings and stored voxels ---


def test_warns_when_the_events_leave_the_camera_rate():
    plan = plan_packets(_uniform(13), rgb_stride=3)
    msgs = plan_warnings(plan, rgb_stride=3, event_rate_mult=1)
    assert len(msgs) == 1 and "--event_rate_mult 3" in msgs[0]
    plan = plan_packets(_uniform(13), rgb_stride=3, event_rate_mult=3)
    assert plan_warnings(plan, rgb_stride=3, event_rate_mult=3) == []


def test_warns_when_the_window_is_not_the_training_one():
    tss = _uniform(13, step=33_333.3)
    stretched = plan_packets(tss, rgb_stride=3)
    msgs = plan_warnings(stretched, rgb_stride=3, event_rate_mult=3, training_window_ms=33.33)
    assert any("trained on 33.3 ms" in m for m in msgs)
    kept = plan_packets(tss, rgb_stride=3, event_window="rgb")
    assert plan_warnings(kept, rgb_stride=3, event_rate_mult=3, training_window_ms=33.33) == []


def test_frames_at_finds_frames_within_tolerance():
    tss = _uniform(5)
    t = np.array([tss[0], tss[1] + 10.0, tss[1] + T / 2, tss[4] - 5.0])
    assert frames_at(t, tss, tol_us=100.0).tolist() == [0, 1, -1, 4]


def test_stored_voxels_serve_packets_on_the_frame_times():
    stored = _uniform(13)
    plan = plan_packets(stored, rgb_stride=3, event_rate_mult=3)
    assert stored_voxels_for(plan, stored).tolist() == list(range(13))
    plan = plan_packets(stored, rgb_stride=3, event_window="rgb")
    assert stored_voxels_for(plan, stored).tolist() == [0, 3, 6, 9, 12]


@pytest.mark.parametrize(
    "kw", [dict(rgb_stride=3), dict(event_rate_mult=2), dict(event_dt_ms=25.0)]
)
def test_stored_voxels_refuse_other_windows(kw):
    stored = _uniform(13)
    with pytest.raises(ValueError, match="--voxelize_online"):
        stored_voxels_for(plan_packets(stored, **kw), stored)


# --- the two grids ---


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_gapless_stream_gives_the_textbook_grid(k):
    """k-1 event-only slots are inserted between each RGB pair."""
    tss = _uniform(5)
    grid, rgb_idx = upsampled_grid(tss, k)

    assert grid.shape[0] == 4 * k + 1  # (N-1)*k + 1
    assert np.allclose(np.diff(grid), T / k)
    # RGB on every k-th slot, in order, and nowhere else.
    assert list(np.flatnonzero(rgb_idx >= 0)) == [i * k for i in range(5)]
    assert list(rgb_idx[rgb_idx >= 0]) == [0, 1, 2, 3, 4]
    assert np.allclose(grid[rgb_idx >= 0], tss)


def test_the_step_is_the_median_not_the_mean():
    """The step is the median interval: with dropped frames the mean overstates it."""
    tss = np.concatenate([_uniform(10), _uniform(5, t0=1_000_000.0 + 20 * T)])
    d = np.diff(tss)
    assert d.mean() > 1.5 * np.median(d), "fixture does not exercise the difference"

    grid, _ = upsampled_grid(tss, 4)
    assert np.allclose(np.diff(grid), median_dt_us(tss) / 4)
    assert np.allclose(np.diff(grid), T / 4)


def test_dropped_frames_become_event_only_slots():
    """A dropped frame becomes an event-only slot, not a wider interval."""
    full = _uniform(20)
    keep = np.array([i for i in range(20) if i not in (5, 6, 7, 8, 13)])
    tss = full[keep]

    grid, rgb_idx = upsampled_grid(tss, 2)

    assert grid.shape[0] == 39  # 19 full intervals * 2 + 1
    assert np.allclose(np.diff(grid), T / 2)  # constant across the gap
    assert int((rgb_idx >= 0).sum()) == len(tss)
    # Every surviving frame sits on its original slot; the deleted ones read -1.
    assert np.allclose(grid[rgb_idx >= 0], tss)
    assert list(rgb_idx[[2 * i for i in (5, 6, 7, 8, 13)]]) == [-1] * 5


@pytest.mark.parametrize("k", [1, 2, 4])
def test_rgb_index_is_a_permutation_of_the_frames(k):
    """Each frame is claimed by exactly one slot, in order."""
    tss = _uniform(30)[[i for i in range(30) if i % 7]]
    _, rgb_idx = upsampled_grid(tss, k)
    named = rgb_idx[rgb_idx >= 0]
    assert list(named) == list(range(len(tss)))


# --- the guard rails ---


@pytest.mark.parametrize("k", [1, 2, 4])
def test_a_stream_off_the_grid_raises_rather_than_mispairing(k):
    """A frame 0.3 steps off the grid raises at every k: the step/4 tolerance scales with k."""
    tss = _uniform(10)
    tss[4] += (T / k) * 0.3
    with pytest.raises(ValueError, match="not on one uniform grid"):
        upsampled_grid(tss, k)


def test_jitter_inside_tolerance_is_accepted():
    """Jitter within tolerance is accepted; the residual also carries `tss[0]`'s jitter."""
    rng = np.random.RandomState(0)
    jitter = 10.0
    tss = _uniform(40) + rng.uniform(-jitter, jitter, size=40)
    grid, rgb_idx = upsampled_grid(tss, 4)
    assert int((rgb_idx >= 0).sum()) == 40
    assert np.abs(grid[rgb_idx >= 0] - tss).max() < 3 * jitter


def test_rate_mult_below_one_raises():
    with pytest.raises(ValueError, match="rate_mult"):
        upsampled_grid(_uniform(5), 0)


def test_frames_closer_than_a_slot_raise():
    """Two frames on one slot would make `rgb_index` lose one of them silently."""
    tss = _uniform(6)
    tss[3] = tss[2] + 5.0
    with pytest.raises(ValueError, match="strictly increasing|nearest slot"):
        upsampled_grid(tss, 1)


def _hku_timestamps():
    """Frame timestamps of HKU-stereo `hku_hdr_tran_rota`, or None when unavailable."""
    from pathlib import Path

    from dapevo.datasets.paths import family_root

    try:
        p = Path(family_root("hku_stereo")) / "hku_hdr_tran_rota" / "tss_imgs_us.txt"
    except Exception:
        return None
    return np.loadtxt(p, dtype=np.float64) if p.is_file() else None


def test_subdivide_splits_each_interval_on_its_own():
    """Frames t0, t1 at k=2 give t0, (t0+t1)/2, t1, whatever the spacing."""
    grid, rgb_idx = subdivided_grid(np.array([0.0, 100.0, 250.0]), 2)
    assert grid.tolist() == [0.0, 50.0, 100.0, 175.0, 250.0]
    assert rgb_idx.tolist() == [0, -1, 1, -1, 2]


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_subdivide_agrees_with_the_uniform_grid_on_a_gapless_stream(k):
    tss = _uniform(20)
    a, ai = subdivided_grid(tss, k)
    b, bi = upsampled_grid(tss, k)
    assert np.allclose(a, b)
    assert ai.tolist() == bi.tolist()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_subdivide_preserves_every_frame_timestamp_exactly(k):
    rng = np.random.default_rng(0)
    tss = np.cumsum(rng.uniform(24_000.0, 46_000.0, size=200))  # irregular intervals
    grid, rgb_idx = subdivided_grid(tss, k)

    assert grid.shape[0] == (len(tss) - 1) * k + 1
    assert rgb_idx[rgb_idx >= 0].tolist() == list(range(len(tss)))
    assert np.array_equal(grid[rgb_idx >= 0], tss)  # exact, not approximate
    assert np.all(np.diff(grid) > 0)


def test_subdivide_accepts_what_the_uniform_grid_rejects():
    rng = np.random.default_rng(1)
    tss = np.cumsum(rng.uniform(24_000.0, 46_000.0, size=200))
    with pytest.raises(ValueError, match="not on one uniform grid"):
        upsampled_grid(tss, 2)
    grid, _ = subdivided_grid(tss, 2)
    assert grid.shape[0] == 2 * (len(tss) - 1) + 1


def test_subdivide_rejects_non_increasing_timestamps():
    with pytest.raises(ValueError, match="strictly increasing"):
        subdivided_grid(np.array([0.0, 100.0, 100.0, 300.0]), 2)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_real_hku_timestamps_cannot_be_filled_but_subdivide_exactly(k):
    """HKU timestamps fail the --fill_missing_rgb grid at every k and subdivide exactly."""
    tss = _hku_timestamps()
    if tss is None:
        pytest.skip("HKU not available on this machine")

    with pytest.raises(ValueError, match="not on one uniform grid"):
        upsampled_grid(tss, k)

    grid, rgb_idx = subdivided_grid(tss, k)
    assert int((rgb_idx >= 0).sum()) == len(tss)
    assert np.array_equal(grid[rgb_idx >= 0], tss)
    # Jitter, not dropouts: every window stays within 2x the median step.
    steps = np.diff(grid)
    assert steps.max() < 2.0 * np.median(steps)
