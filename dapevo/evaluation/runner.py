"""Run the tracker on one sequence: build it, feed the packets, write trajectory and timing."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dapevo.config import DAPEVOConfig
from dapevo.evaluation.cli import build_dapevo_cfg
from dapevo.evaluation.output_layout import RunPaths, ensure, voxelization_config
from dapevo.evaluation.trajectory_io import write_trajectory_tum
from dapevo.models.build import build_network, build_tracker
from dapevo.stream.synchronizer import build_packets

# Timing and culling stats of the last run in this process, read by
# `reporting.write_metrics_json`.
_LAST_TIMING: dict = {}
_LAST_CULL: dict = {}

# The network of the last run, reused when the next run asks for the same one.
_NETWORK: dict = {}


def last_timing() -> dict:
    """The per-component timing of the most recent `run_once` in this process."""
    return dict(_LAST_TIMING)


def last_cull_stats() -> dict:
    """The culling telemetry of the most recent `run_once` in this process."""
    return dict(_LAST_CULL)


def get_network(cfg: DAPEVOConfig):
    """`build_network(cfg)`, reusing the previous run's network when it is the same one.

    The cache key must list every field `build_network` reads.
    """
    key = (
        cfg.arch,
        cfg.checkpoint,
        cfg.event_voxel_bins,
        cfg.event_patch_selector,
        cfg.gate_override,
        cfg.drop_modality,
    )
    if _NETWORK.get("key") != key:
        _NETWORK.clear()  # free the old network before building
        _NETWORK.update(key=key, network=build_network(cfg))
    return _NETWORK["network"]


def dynamo_compile_seconds() -> float:
    """Total `torch.compile` time so far, in seconds (0.0 if unavailable)."""
    try:
        from torch._dynamo.utils import compile_times

        headers, values = compile_times(repr="csv", aggregate=True)
        if not values:
            return 0.0
        outer = dict(zip(headers, values)).get("_compile.<locals>.compile_inner")
        # The phases are nested; the outermost is the longest one.
        return float(outer) if outer is not None else max(float(v) for v in values)
    except Exception:
        return 0.0


def warn_if_compiled_in_loop(compile_s: float, n_frames: int) -> None:
    """Warn when `torch.compile` ran inside the timed loop, which skews the timings."""
    if compile_s <= 0.05:
        return
    print(
        f"  ! torch.compile ran for {compile_s:.1f}s INSIDE the timed loop "
        f"({1000.0 * compile_s / max(n_frames, 1):.1f} ms/frame of the mean). "
        "warmup() did not cover the shapes the loop used — read the medians, and "
        "re-check with TORCH_LOGS=recompiles."
    )


# Per-stage frame components, in print order.
COMPONENTS = (
    # Host-to-device packet copy, timed by the harness rather than the tracker.
    ("Packet upload", "upload_ms"),
    ("Patchify", "patchify_ms"),
    ("Stash features", "stash_ms"),
    ("Edge append", "edges_ms"),
    ("Reproject", "reproject_ms"),
    ("Correlation", "corr_ms"),
    ("Agg layout", "layout_ms"),
    ("Update operator", "update_op_ms"),
    ("BA", "ba_ms"),
    ("Keyframe management", "keyframe_ms"),
)


def print_component_table(
    component_stats: dict, frame_ms: float, stat: str = "mean_ms", title: str = ""
) -> None:
    """Print the ms/frame cost breakdown for `stat` ('mean_ms' or 'median_ms')."""
    if not component_stats:
        return
    known = sum(component_stats.get(k, {}).get(stat, 0.0) for _, k in COMPONENTS)
    label = f"ms/frame ({stat.replace('_ms', '')})"
    head = f"Component{title}"
    print(f"\n{head:<26} {label:>16}")
    print("─" * 44)
    for name, key in COMPONENTS:
        print(f"  {name:<24} {component_stats.get(key, {}).get(stat, 0.0):>14.1f}")
    print(f"  {'Everything else':<24} {max(0.0, frame_ms - known):>14.1f}")
    print("─" * 44)
    print(f"  {'Total':<24} {frame_ms:>14.1f}")


def run_once(args: argparse.Namespace, cfg: DAPEVOConfig, packets, paths: "RunPaths") -> None:
    """Build the network and tracker, feed `packets`, and write the trajectory.

    `packets` is a list of `SyncPacket` or, with `--stream_packets`, a `PrefetchIterator`.
    """
    # Exact for lists, an upper bound when streaming (buffer sizing and progress only).
    n_packets = (
        len(packets) if hasattr(packets, "__len__") else getattr(packets, "approx_len", None)
    )

    network = get_network(cfg)

    # Image size from the first packet; without RGB, from its voxel (same H, W).
    sample = packets[0] if hasattr(packets, "__getitem__") else packets.peek()
    sample_img = sample.rgb_frame if sample.rgb_frame is not None else sample.event_voxel
    ht, wd = int(sample_img.shape[-2]), int(sample_img.shape[-1])

    as_given = getattr(args, "keyframe_thresh_as_given", ())
    tracker = build_tracker(cfg, network, ht, wd, n_packets=n_packets, as_given=as_given)
    print(
        "[keyframes] "
        + ", ".join(
            f"{name} {value:g} ({'as given' if name in as_given else f'scaled to {wd} px width'})"
            for name, value in (
                ("keyframe_thresh", tracker.keyframe_thresh),
                ("keyframe_thresh_evt_only", tracker.keyframe_thresh_evt_only),
            )
            if value is not None
        )
    )

    try:
        from tqdm.auto import tqdm  # type: ignore
    except Exception:
        tqdm = None  # type: ignore

    # Compile before timing starts; `warmup()` restores the RNG state.
    warmup_s = tracker.warmup()
    if warmup_s > 1.0:
        print(f"[model] compiled in {warmup_s:.1f} s")
    compile_s0 = dynamo_compile_seconds()

    print(f"[model] running {cfg.arch.upper()}", flush=True)
    pkt_iter = packets
    if tqdm is not None:
        pkt_iter = tqdm(packets, total=n_packets, desc=cfg.arch.upper(), unit="frame")

    # Host-to-device copies go through one persistent pinned buffer per input slot.
    _staging: dict[str, torch.Tensor] = {}

    def _to_cuda(t, slot: str):
        if t is None or t.is_cuda:
            return t
        buf = _staging.get(slot)
        if buf is None or buf.shape != t.shape or buf.dtype != t.dtype:
            buf = torch.empty(t.shape, dtype=t.dtype).pin_memory()
            _staging[slot] = buf
        buf.copy_(t)
        # Reusing `buf` is safe because the loop synchronizes before the next packet.
        return buf.cuda(non_blocking=True)

    frame_times: list[float] = []
    # The upload is part of the frame time and is reported as its own stage.
    upload_s = 0.0
    for i, pkt in enumerate(pkt_iter):
        _t0 = time.perf_counter()
        _rgb = _to_cuda(pkt.rgb_frame, "rgb")
        _vox = _to_cuda(pkt.event_voxel, "voxel")
        _intr = _to_cuda(pkt.rgb_intrinsics, "intrinsics")
        _t_up = time.perf_counter()
        tracker(tstamp=float(pkt.timestamp), rgb_image=_rgb, voxel=_vox, intrinsics=_intr)
        torch.cuda.synchronize()
        _t1 = time.perf_counter()
        upload_s += _t_up - _t0
        frame_times.append(_t1 - _t0)

        if tqdm is not None:
            pkt_iter.set_postfix(  # type: ignore[attr-defined]
                keyframes=tracker.n,
                n_edges=tracker.pg.ii.numel(),
            )
        elif cfg.debug and (i % 50 == 0):
            print(
                f"[dapevo] processed packet {i}/{n_packets} "
                f"n_frames={tracker.n} n_edges={tracker.pg.ii.numel()}"
            )

    # Loop only: `terminate()` runs outside the frame clock.
    compile_in_loop_s = dynamo_compile_seconds() - compile_s0

    poses, tstamps = tracker.terminate()
    out_path = paths.trajectory
    write_trajectory_tum(out_path, poses, tstamps)
    print(f"[dapevo] wrote trajectory: {out_path} ({len(poses)} poses)")

    if frame_times:
        fps_per_frame = [1.0 / t for t in frame_times]
        timing: dict = {
            "n_frames": len(frame_times),
            "fps_mean": float(len(frame_times) / sum(frame_times)),
            "fps_median": float(np.median(fps_per_frame)),
            "fps_min": float(min(fps_per_frame)),
            "total_time_s": float(sum(frame_times)),
            # Paid once per process; reported separately and excluded from fps.
            "compile_warmup_s": float(warmup_s),
        }
        component_stats = tracker.component_timing_stats()
        # Host wall time of the upload. Only a mean is kept, so mean and median match.
        up_ms = 1000.0 * upload_s / len(frame_times)
        component_stats["upload_ms"] = {"mean_ms": up_ms, "median_ms": up_ms}

        # "Everything else" = mean frame time minus the timed components.
        mean_frame_ms = 1000.0 / timing["fps_mean"]
        known_sum_ms = sum(component_stats.get(k, {}).get("mean_ms", 0.0) for _, k in COMPONENTS)
        timing["everything_else_ms"] = max(0.0, mean_frame_ms - known_sum_ms)

        for comp_name, comp in component_stats.items():
            for stat_key, val in comp.items():
                timing[f"{comp_name}_{stat_key}"] = val

        # Folded into metrics.json by `write_metrics_json`; the file is for --debug.
        _LAST_TIMING.clear()
        _LAST_TIMING.update(timing)
        if cfg.debug:
            with open(ensure(paths.timing), "w", encoding="utf-8") as _f:
                json.dump(timing, _f, indent=2)

        print(f"[dapevo] fps: mean={timing['fps_mean']:.1f} | median={timing['fps_median']:.1f}")
        if cfg.debug:
            print_component_table(component_stats, mean_frame_ms, "mean_ms")
            print_component_table(component_stats, 1000.0 / timing["fps_median"], "median_ms")
        warn_if_compiled_in_loop(compile_in_loop_s, len(frame_times))

    # Culling counts go into metrics.json, next to the packet schedule that shaped them.
    stats = tracker.cull_stats
    payload = {
        **stats,
        "rgb_stride": int(cfg.rgb_stride),
        "rgb_phase": int(cfg.rgb_phase) % max(1, int(cfg.rgb_stride)),
        "event_rate_mult": int(getattr(args, "event_rate_mult", None) or 1),
        # Packets whose RGB the dataset marks unusable; set by the packet source.
        "n_rgb_dropped_invalid": int(args.inputs.n_rgb_dropped_invalid),
    }
    _LAST_CULL.clear()
    _LAST_CULL.update({f"cull_{k}": v for k, v in payload.items()})
    if cfg.debug:
        print(
            f"[dapevo] culling: kept {stats['kept_rgb']}/{stats['kept_total']} RGB, "
            f"retained_rgb_fraction={stats['retained_rgb_fraction']:.3f}, "
            f"{stats['n_culled']} culled"
        )


def run_single_sequence(args: argparse.Namespace, paths: "RunPaths") -> Path:
    """Run the tracker on one sequence and return the trajectory path.

    `--max_packets 0` means the whole sequence.
    """
    import torch

    args.sequence = str(args.sequence)
    args.max_packets = int(args.max_packets) if int(args.max_packets) > 0 else sys.maxsize

    cfg = build_dapevo_cfg(args)
    cfg_json = paths.config_json
    cfg.to_json(str(cfg_json))
    # Augment with the voxelization settings (not part of DAPEVOConfig).
    with open(cfg_json, "r", encoding="utf-8") as f:
        cfg_data = json.load(f)
    cfg_data["voxelization"] = voxelization_config(args, cfg)
    with open(cfg_json, "w", encoding="utf-8") as f:
        json.dump(cfg_data, f, indent=2)

    with torch.no_grad():
        print(f"[data] reading {args.sequence} ...", flush=True)
        t0 = time.perf_counter()
        packets = build_packets(args, cfg)
        if not packets:
            raise RuntimeError("No packets.")
        n = len(packets) if hasattr(packets, "__len__") else getattr(packets, "approx_len", "?")
        ready = (
            "streaming"
            if not hasattr(packets, "__len__")
            else f"ready in {time.perf_counter() - t0:.1f} s"
        )
        print(f"[data] {n} packets {ready}")
        run_once(args, cfg, packets, paths=paths)

    est_path = paths.trajectory
    if not est_path.is_file():
        raise FileNotFoundError(f"DAPEVO did not produce {est_path}")
    return est_path
