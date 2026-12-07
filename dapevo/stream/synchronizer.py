"""Build the `SyncPacket` stream the tracker consumes from a dataset's frames and events.

`build_packets` plans the packets with `plan_packets`, then fills each one with its RGB
frame, if any, and its event voxel (voxelized online or read from stored voxels).
Under `arch: dpvo` the packets carry RGB only.
"""

from __future__ import annotations

import argparse
import queue
import threading
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator, Optional, TypeVar

import numpy as np
import torch

from dapevo.config import DAPEVOConfig, arch_has_events


@dataclass
class SyncPacket:
    """One packet: an RGB frame and/or an event voxel at one timestamp."""

    keyframe_id: int  # packet index
    rgb_frame: Optional[torch.Tensor]  # CHW image, or None for an event-only packet
    rgb_intrinsics: torch.Tensor  # fx, fy, cx, cy
    event_voxel: Optional[torch.Tensor]  # CHW voxel grid, or None for RGB-only architectures
    event_intrinsics: torch.Tensor  # fx, fy, cx, cy
    timestamp: float  # us; the RGB frame time when there is one
    event_t_start: Optional[float] = None  # voxel integration window, us
    event_t_end: Optional[float] = None


T = TypeVar("T")

_SENTINEL = object()


class PrefetchIterator(Iterator[T]):
    """Iterate `src` while a background thread keeps `depth` items ready (`--stream_packets`).

    Producers should yield CPU tensors and stay CUDA-free; their exceptions are re-raised
    from `__next__`. `approx_len` is an upper bound on the item count.
    """

    def __init__(self, src: Iterable[T], depth: int = 4, approx_len: Optional[int] = None):
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.approx_len = approx_len
        self._queue: "queue.Queue" = queue.Queue(maxsize=depth)
        self._peeked: list[T] = []
        self._exhausted = False
        self._thread = threading.Thread(
            target=self._worker, args=(iter(src),), daemon=True, name="packet-prefetch"
        )
        self._thread.start()

    def _worker(self, it: Iterator[T]) -> None:
        try:
            for item in it:
                self._queue.put(item)
        except BaseException as exc:  # propagate to the consumer
            self._queue.put(exc)
            return
        self._queue.put(_SENTINEL)

    def peek(self) -> T:
        """Return the first item without consuming it (blocks until ready)."""
        if not self._peeked:
            self._peeked.append(self.__next__())
        return self._peeked[0]

    def __iter__(self) -> "PrefetchIterator[T]":
        return self

    def __next__(self) -> T:
        if self._peeked:
            return self._peeked.pop(0)
        if self._exhausted:
            raise StopIteration
        item = self._queue.get()
        if item is _SENTINEL:
            self._exhausted = True
            raise StopIteration
        if isinstance(item, BaseException):
            self._exhausted = True
            raise item
        return item


def build_packets(args: argparse.Namespace, cfg: DAPEVOConfig):
    """Build the packet stream for `args.sequence`.

    `args.max_packets` counts camera frames from `args.start_index`; the packets are
    planned on those frames. Returns a list, or a `PrefetchIterator` with `--stream_packets`.
    """
    from .packet_plan import plan_packets, plan_warnings, stored_voxels_for
    from .stream_loader import (
        iter_rgb_frames,
        iter_voxels,
        iter_voxels_online,
        sliced_rgb_timestamps_us,
        stored_voxel_timestamps_us,
    )

    seq = Path(args.sequence)
    inputs = args.inputs
    if args.intrinsics_file:
        p = Path(args.intrinsics_file).expanduser().resolve()
        calib = np.loadtxt(str(p)).astype(np.float32).reshape(-1)
        if calib.size != 4:
            raise ValueError(f"--intrinsics_file must contain 4 floats, got {calib.size}")
        args.intrinsics = [float(x) for x in calib.tolist()]
        print(
            f"[data] intrinsics from {p.name}: fx fy cx cy = "
            f"{[round(v, 2) for v in args.intrinsics]}"
        )

    rgb_dir = (
        Path(args.rgb_dir).expanduser().resolve()
        if getattr(args, "rgb_dir", None)
        else seq / "images_undistorted"
    )
    streaming = bool(getattr(args, "stream_packets", False))
    # The streaming loader thread stays CUDA-free; the tracking loop moves tensors to the GPU.
    device = "cpu" if streaming else None
    # Some datasets store raw frame and event timestamps in ns; both are rescaled to us.
    ts_scale = 1e-3 if inputs.time_unit == "ns" else 1.0
    events = arch_has_events(getattr(cfg, "arch", None))
    rate_mult = int(getattr(args, "event_rate_mult", None) or 1)
    fill = bool(getattr(args, "fill_missing_rgb", False))
    if not events and (rate_mult > 1 or fill):
        raise ValueError(
            f"arch='{cfg.arch}' has no event branch, so it cannot track the event-only "
            "packets --event_rate_mult and --fill_missing_rgb add. Use arch='dapevo'."
        )

    tss = sliced_rgb_timestamps_us(
        str(rgb_dir),
        tss_file=args.timestamps,
        ext=args.rgb_ext,
        start_index=args.start_index,
        ts_scale=ts_scale,
    )
    max_frames = int(args.max_packets) if args.max_packets and int(args.max_packets) > 0 else 0
    if max_frames:
        tss = tss[:max_frames]
    plan = plan_packets(
        tss,
        rgb_stride=int(cfg.rgb_stride),
        rgb_phase=int(cfg.rgb_phase),
        event_rate_mult=rate_mult,
        fill_missing_rgb=fill,
        event_window=getattr(args, "event_window", None) or "packets",
        event_dt_ms=getattr(args, "event_dt_ms", None),
    )
    print(plan.summary(events=events))
    if events:
        for msg in plan_warnings(
            plan,
            rgb_stride=int(cfg.rgb_stride),
            event_rate_mult=rate_mult,
            training_window_ms=inputs.training_window_ms,
        ):
            warnings.warn(msg, stacklevel=2)

    invalid_rgb_tss = _invalid_rgb_timestamps(args, rgb_dir, ts_scale)
    rgb_iter, _ = iter_rgb_frames(
        str(rgb_dir),
        tss_file=args.timestamps,
        ext=args.rgb_ext,
        intrinsics=args.intrinsics,
        start_index=args.start_index,
        indices=plan.frame[plan.frame >= 0],
        ts_scale=ts_scale,
        device=device,
        remap=inputs.rgb_remap,
    )

    # Stored voxels, when the dataset's `prepare` found them; else voxelized online.
    vox_dir = inputs.vox_dir if events else None
    if not events:
        vox_iter = None
    elif vox_dir is not None:
        stored = stored_voxel_timestamps_us(vox_dir, tss_file=inputs.vox_timestamps, ext=".h5")
        print(f"[voxelization] prevoxelized voxels from {vox_dir}")
        vox_iter, _ = iter_voxels(
            vox_dir,
            tss_file=inputs.vox_timestamps,
            ext=".h5",
            intrinsics=args.intrinsics,
            indices=stored_voxels_for(plan, stored),
            device=device,
        )
    else:
        print(f"[voxelization] online from raw events, {int(cfg.event_voxel_bins)} bins")
        vox_iter, _ = iter_voxels_online(
            _event_source(args),
            windows=plan.windows(),
            intrinsics=args.intrinsics,
            nbins=int(cfg.event_voxel_bins),
            device=device,
        )

    _dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    intr = torch.as_tensor(list(args.intrinsics), dtype=torch.float32, device=_dev)
    windows = plan.windows()

    def _gen():
        rgb_it = iter(rgb_iter)
        vox_it = iter(vox_iter) if vox_iter is not None else None
        for p, (t, f) in enumerate(zip(plan.times_us.tolist(), plan.frame.tolist())):
            voxel = next(vox_it)[0] if vox_it is not None else None
            rgb = next(rgb_it)[0] if f >= 0 else None
            yield SyncPacket(
                keyframe_id=p,
                rgb_frame=rgb,
                rgb_intrinsics=intr,
                event_voxel=voxel,
                event_intrinsics=intr,
                timestamp=float(t),
                event_t_start=windows[p][1] if events else None,
                event_t_end=windows[p][2] if events else None,
            )

    packet_gen = _drop_invalid_rgb(inputs, _gen(), invalid_rgb_tss, rgb_only=not events)
    if streaming:
        return PrefetchIterator(packet_gen, depth=4, approx_len=len(plan.times_us))
    return list(packet_gen)


def _invalid_rgb_timestamps(args: argparse.Namespace, rgb_dir: Path, ts_scale: float):
    """Timestamps (us) of the frames named in `args.inputs.invalid_rgb_names`."""
    names = args.inputs.invalid_rgb_names
    if not names:
        return frozenset()
    from .stream_loader import _sorted_files, sliced_rgb_timestamps_us

    files = _sorted_files(Path(rgb_dir), args.rgb_ext)
    tss = sliced_rgb_timestamps_us(
        str(rgb_dir), tss_file=args.timestamps, ext=args.rgb_ext, ts_scale=ts_scale
    )
    return frozenset(float(t) for f, t in zip(files, tss) if f.name in names)


def _drop_invalid_rgb(inputs, packets, bad, *, rgb_only: bool = False):
    """Remove the RGB of the packets with timestamps in `bad`.

    On a fused stream the packet stays, event-only; on an RGB-only stream it is deleted.
    The number of affected packets is stored in `inputs.n_rgb_dropped_invalid`.
    """
    inputs.n_rgb_dropped_invalid = 0
    if not bad:
        return packets
    print(
        f"[rgb] {len(bad)} invalid RGB frame(s) in the sequence: "
        + (
            "their packets are deleted (no events to fall back on)"
            if rgb_only
            else "their packets are tracked on events only"
        )
    )

    def _gen():
        for p in packets:
            if p.rgb_frame is not None and float(p.timestamp) in bad:
                inputs.n_rgb_dropped_invalid += 1
                if rgb_only:
                    continue
                p = replace(p, rgb_frame=None)
            yield p

    return _gen()


def _event_source(args: argparse.Namespace):
    """Build the dataset's raw-event reader."""
    factory = args.inputs.event_source_factory
    if factory is None:
        raise ValueError(
            "reading events needs a dataset event_source_factory; run through "
            "scripts/evaluate.py --dataset <family>."
        )
    return factory(args)
