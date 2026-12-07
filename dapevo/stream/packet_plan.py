"""When the packets of a sequence happen, and the event window of each.

All timestamps are in microseconds. A window is `(label_us, t_start_us, t_end_us)`: the
integration interval plus the timestamp its voxel is labeled with. Every window of a
sequence has the same width and is centered on its timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# How wide the event windows are: the spacing of the packets, or the camera's own
# frame interval before `rgb_stride`.
EVENT_WINDOW_CHOICES = ("packets", "rgb")

Window = Tuple[float, float, float]  # (label_us, t_start_us, t_end_us)


def median_dt_us(tss_us: np.ndarray) -> float:
    """Median consecutive frame interval in us; 0.0 for fewer than 2 frames."""
    tss = np.asarray(tss_us, dtype=np.float64)
    return float(np.median(np.diff(tss))) if tss.shape[0] > 1 else 0.0


def integration_window(tss: np.ndarray, i: int, dt: float) -> Tuple[float, float]:
    """Interval `[t_i - dt/2, t_i + dt/2]` for frame `i`; `tss` and `dt` share a unit."""
    half = dt / 2.0
    ts_i = float(tss[i])
    return ts_i - half, ts_i + half


def rgb_windows(tss_us: np.ndarray, dt_us: float) -> List[Window]:
    """One window per frame timestamp, labeled with that timestamp."""
    tss = np.asarray(tss_us, dtype=np.float64)
    out: List[Window] = []
    for i in range(tss.shape[0]):
        t0, t1 = integration_window(tss, i, dt_us)
        out.append((float(tss[i]), float(t0), float(t1)))
    return out


def upsampled_grid(tss_us: np.ndarray, rate_mult: int) -> Tuple[np.ndarray, np.ndarray]:
    """`--fill_missing_rgb`: a uniform grid with step `median_dt / rate_mult`.

    Returns `(grid_us, rgb_index)`: `rgb_index[g]` is the index into `tss_us` of the
    frame on slot `g`, or -1 for a slot without RGB (inserted, or dropped by the camera).
    Raises when the frames do not lie on one uniform grid: a frame more than `step/4`
    from its nearest slot, or two frames on one slot.
    """
    rate_mult = int(rate_mult)
    if rate_mult < 1:
        raise ValueError(f"rate_mult must be >= 1, got {rate_mult}")
    tss = np.asarray(tss_us, dtype=np.float64)
    if tss.shape[0] < 2:
        return tss.copy(), np.arange(tss.shape[0], dtype=np.int64)

    step = median_dt_us(tss) / rate_mult
    if step <= 0.0:
        raise ValueError("median frame interval is not positive; cannot build a grid")

    n_slots = int(round((float(tss[-1]) - float(tss[0])) / step)) + 1
    grid = float(tss[0]) + step * np.arange(n_slots, dtype=np.float64)

    slots_f = (tss - float(tss[0])) / step
    slots = np.rint(slots_f).astype(np.int64)
    resid = np.abs(slots_f - slots) * step
    worst = int(np.argmax(resid))
    if resid[worst] > step / 4.0:
        raise ValueError(
            "--fill_missing_rgb cannot be used: the frame timestamps are not on one "
            f"uniform grid. Frame {worst} (t={tss[worst]:.1f} us) is {resid[worst]:.1f} us "
            f"from the nearest slot of a {step:.1f} us grid."
        )
    if np.any(np.diff(slots) <= 0):
        bad = int(np.argmin(np.diff(slots)))
        raise ValueError(
            f"RGB frames {bad} and {bad + 1} map to grid slots {slots[bad]} and "
            f"{slots[bad + 1]}; frame timestamps must be strictly increasing and no "
            f"closer than one {step:.1f} us slot."
        )

    rgb_index = np.full(n_slots, -1, dtype=np.int64)
    rgb_index[slots] = np.arange(tss.shape[0], dtype=np.int64)
    return grid, rgb_index


def subdivided_grid(tss_us: np.ndarray, rate_mult: int) -> Tuple[np.ndarray, np.ndarray]:
    """The default grid: each interval between consecutive frames split into `rate_mult`.

    Same `(grid_us, rgb_index)` return as `upsampled_grid`. The grid has
    `(n-1) * rate_mult + 1` slots and frame `i` keeps its exact timestamp on slot
    `i * rate_mult`. A dropped frame is not filled.
    """
    rate_mult = int(rate_mult)
    if rate_mult < 1:
        raise ValueError(f"rate_mult must be >= 1, got {rate_mult}")
    tss = np.asarray(tss_us, dtype=np.float64)
    n = int(tss.shape[0])
    if n < 2:
        return tss.copy(), np.arange(n, dtype=np.int64)

    d = np.diff(tss)
    if np.any(d <= 0.0):
        bad = int(np.argmin(d))
        raise ValueError(
            f"RGB frame timestamps must be strictly increasing, but frame {bad} "
            f"(t={tss[bad]:.1f} us) is not before frame {bad + 1} (t={tss[bad + 1]:.1f} us)."
        )

    # Interval i contributes `rate_mult` slots in [t_i, t_{i+1}); the last frame closes the grid.
    frac = np.arange(rate_mult, dtype=np.float64) / float(rate_mult)  # (rate_mult,)
    inner = tss[:-1, None] + d[:, None] * frac[None, :]  # (n-1, rate_mult)
    grid = np.concatenate([inner.reshape(-1), tss[-1:]])

    rgb_index = np.full(grid.shape[0], -1, dtype=np.int64)
    rgb_index[::rate_mult] = np.arange(n, dtype=np.int64)
    return grid, rgb_index


@dataclass(frozen=True)
class PacketPlan:
    """The packets of a sequence and the width of their event windows.

    `times_us[p]` is packet `p`'s time and the center of its event window. `frame[p]` is
    the index of the RGB frame it carries, or -1 for an event-only packet.
    """

    times_us: np.ndarray
    frame: np.ndarray
    window_us: float
    window_source: str

    def windows(self) -> List[Window]:
        return rgb_windows(self.times_us, self.window_us)

    def summary(self, events: bool = True) -> str:
        """One line: packet count, RGB and event rates, window width."""
        t = self.times_us
        span_s = float(t[-1] - t[0]) * 1e-6 if len(t) > 1 else 0.0
        t_rgb = t[self.frame >= 0]

        def rate(ts):
            span = float(ts[-1] - ts[0]) * 1e-6 if len(ts) > 1 else 0.0
            return (len(ts) - 1) / span if span > 0 else 0.0

        line = (
            f"[packets] {len(t)} over {span_s:.1f} s: RGB mean {rate(t_rgb):.1f} Hz "
            f"({len(t_rgb)} packets)"
        )
        if events:
            line += (
                f", events mean {rate(t):.1f} Hz ({len(t)} packets); event window "
                f"{self.window_us * 1e-3:.1f} ms ({self.window_source})"
            )
        return line


def keeps_rgb(index: int, stride: int, phase: int = 0) -> bool:
    """True if frame `index` is kept, i.e. `(index + phase) % stride == 0`."""
    stride = max(1, int(stride))
    return ((int(index) + int(phase) % stride) % stride) == 0


def plan_packets(
    frame_tss_us: np.ndarray,
    *,
    rgb_stride: int = 1,
    rgb_phase: int = 0,
    event_rate_mult: int = 1,
    fill_missing_rgb: bool = False,
    event_window: str = "packets",
    event_dt_ms: Optional[float] = None,
) -> PacketPlan:
    """Plan the packets for a sequence's RGB frames (timestamps in us, already clipped).

    `rgb_stride` K keeps every K-th frame (`rgb_phase` picks which) and `event_rate_mult`
    M puts M equally spaced packets in each interval between kept frames.
    `fill_missing_rgb` uses one uniform grid at the median frame interval / M instead, so
    a dropped frame becomes an event-only packet (needs `rgb_stride` 1).
    Window width: `event_dt_ms` if given, else the median interval of all RGB frames
    (`event_window="rgb"`) or the median packet spacing (default).
    """
    tss = np.asarray(frame_tss_us, dtype=np.float64)
    k, m = int(rgb_stride), int(event_rate_mult)
    if k < 1:
        raise ValueError(f"rgb_stride must be >= 1, got {k}")
    if m < 1:
        raise ValueError(f"event_rate_mult must be >= 1, got {m}")
    if event_window not in EVENT_WINDOW_CHOICES:
        raise ValueError(
            f"event_window must be one of {EVENT_WINDOW_CHOICES}, got {event_window!r}"
        )

    if fill_missing_rgb:
        if k != 1:
            raise ValueError(
                f"--fill_missing_rgb fills the frames the camera dropped, on a grid at its "
                f"frame rate, so it needs rgb_stride 1 (got {k})."
            )
        times, frame = upsampled_grid(tss, m)
        times = times.copy()
        has = frame >= 0
        times[has] = tss[frame[has]]
    else:
        kept = np.array([i for i in range(len(tss)) if keeps_rgb(i, k, rgb_phase)], dtype=np.int64)
        times, sub = subdivided_grid(tss[kept], m)
        frame = np.where(sub >= 0, kept[np.maximum(sub, 0)], -1)

    if event_dt_ms is not None:
        width, source = float(event_dt_ms) * 1e3, "fixed by --event_dt_ms"
    elif event_window == "rgb":
        width, source = median_dt_us(tss), "median RGB frame interval"
    else:
        width, source = median_dt_us(times), "median packet spacing"
    return PacketPlan(times, frame.astype(np.int64), width, source)


def plan_warnings(
    plan: PacketPlan,
    *,
    rgb_stride: int,
    event_rate_mult: int,
    training_window_ms: Optional[float] = None,
) -> List[str]:
    """Warnings for a fused run: events not at the camera's rate, or untrained window widths."""
    out = []
    k, m = int(rgb_stride), int(event_rate_mult)
    if k > 1 and m != k:
        out.append(
            f"rgb_stride {k} with event_rate_mult {m}: the events run at {m}/{k} of the "
            f"camera's frame rate. Pass --event_rate_mult {k} to keep them at the camera's "
            f"rate, with RGB on one packet in {k}."
        )
    if training_window_ms is not None:
        got = plan.window_us * 1e-3
        if abs(got - training_window_ms) > 0.01 * training_window_ms:
            out.append(
                f"the event windows are {got:.1f} ms, but the model was trained on "
                f"{training_window_ms:.1f} ms windows. With rgb_stride K, pass "
                "--event_rate_mult K (events at the camera's rate) or --event_window rgb "
                f"(keep {training_window_ms:.1f} ms windows)."
            )
    return out


def frames_at(times_us: np.ndarray, frame_tss_us: np.ndarray, tol_us: float) -> np.ndarray:
    """For each time, the index of the frame within `tol_us` of it, else -1."""
    tss = np.asarray(frame_tss_us, dtype=np.float64)
    t = np.asarray(times_us, dtype=np.float64)
    if len(tss) == 0:
        return np.full(len(t), -1, dtype=np.int64)
    hi = (
        np.clip(np.searchsorted(tss, t), 1, len(tss) - 1)
        if len(tss) > 1
        else np.zeros(len(t), dtype=np.int64)
    )
    lo = np.maximum(hi - 1, 0)
    near = np.where(np.abs(tss[lo] - t) <= np.abs(tss[hi] - t), lo, hi)
    return np.where(np.abs(tss[near] - t) <= tol_us, near, -1).astype(np.int64)


def stored_voxels_for(plan: PacketPlan, stored_tss_us: Sequence[float]) -> np.ndarray:
    """Index of the stored (prevoxelized) voxel for each packet.

    Raises unless every packet lies on a stored frame time with the stored window width.
    """
    stored = np.asarray(stored_tss_us, dtype=np.float64)
    stored_w = median_dt_us(stored)
    tol = 0.01 * stored_w
    idx = frames_at(plan.times_us, stored, tol)
    if abs(plan.window_us - stored_w) > tol or (idx < 0).any():
        raise ValueError(
            f"the stored voxels cover {stored_w * 1e-3:.1f} ms windows on the camera's frame "
            f"times, but these packets need {plan.window_us * 1e-3:.1f} ms windows"
            + (f" and {int((idx < 0).sum())} fall between frames" if (idx < 0).any() else "")
            + ". Pass --voxelize_online, or keep the stored windows: --event_rate_mult "
            "equal to rgb_stride, or --event_window rgb."
        )
    return idx
