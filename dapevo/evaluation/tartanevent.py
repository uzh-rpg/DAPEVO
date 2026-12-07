"""The driver behind `scripts/evaluate_tartanevent.py`: ATE, AUC and FPS on TartanEvent.

Follows DPVO's `evaluate_tartan.py`. Ground truth is index-aligned, not timestamped, and
the next sequence loads in the background while the current one is tracked.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import json
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from evo.core.geometry import GeometryException
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from dapevo.config import DAPEVOConfig, load_run_config
from dapevo.datasets.tartan import NED_TO_XYZ_PERM, TARTAN_INTRINSICS, TRAINING_WINDOW_MS
from dapevo.evaluation.ate import ape_rmse
from dapevo.evaluation.cli import (
    DEFAULT_MODEL_CONFIG,
    add_model_cli_args,
    add_packet_plan_cli_args,
    build_dapevo_cfg,
    typed_keyframe_thresholds,
)
from dapevo.evaluation.output_layout import packet_plan_tag, tartanevent_output_dir
from dapevo.evaluation.reporting import plot_trajectory
from dapevo.evaluation.runner import (
    dynamo_compile_seconds,
    print_component_table,
    warn_if_compiled_in_loop,
)
from dapevo.models.build import build_network, build_tracker
from dapevo.models.vonet import DAPEVONet
from dapevo.stream import degradations as degr
from dapevo.stream.packet_plan import (
    frames_at,
    median_dt_us,
    plan_packets,
    plan_warnings,
    stored_voxels_for,
)
from dapevo.stream.stream_loader import (
    iter_rgb_frames,
    iter_voxels,
    sliced_rgb_timestamps_us,
    stored_voxel_timestamps_us,
)
from dapevo.stream.synchronizer import SyncPacket

_DEFAULT_SPLIT = Path(__file__).resolve().parents[2] / "configs/splits/tartan/tartan_val.txt"

# Culling stats of the most recent `run_sequence`, read from `tracker.cull_stats`.
_LAST_CULL: Dict = {}


def ate(traj_ref: PoseTrajectory3D, traj_est: PoseTrajectory3D) -> float:
    """RMSE of the translation error after Sim3 alignment."""
    return float(ape_rmse(traj_ref, traj_est).stats["rmse"])


def _make_traj_est(poses: np.ndarray, tstamps: np.ndarray) -> PoseTrajectory3D:
    """Wrap (N, 7) poses with xyzw quaternions as an evo trajectory."""
    return PoseTrajectory3D(
        positions_xyz=poses[:, :3],
        orientations_quat_wxyz=poses[:, [6, 3, 4, 5]],
        timestamps=tstamps,
    )


def _make_traj_ref(pose_path: Path, rows: np.ndarray, tstamps: np.ndarray) -> PoseTrajectory3D:
    """GT trajectory, converted from NED: row `rows[i]` of `pose_left.txt` for pose i."""
    gt = np.loadtxt(str(pose_path), delimiter=" ")
    if gt.ndim == 1:
        gt = gt.reshape(1, -1)
    # Rows and columns are indexed separately: `gt[rows, PERM]` would broadcast them.
    gt = gt[rows][:, NED_TO_XYZ_PERM]
    return PoseTrajectory3D(
        positions_xyz=gt[:, :3],
        orientations_quat_wxyz=gt[:, 3:],
        timestamps=tstamps,
    )


def _gt_rows_for(data: "_SeqData", tstamps: np.ndarray) -> np.ndarray:
    """GT row of each estimated pose, or -1 when its packet falls between camera frames."""
    by_ts = {float(p.timestamp): int(r) for p, r in zip(data.packets, data.gt_rows)}
    return np.array([by_ts[float(t)] for t in tstamps], dtype=np.int64)


class _SeqData:
    """The packets of one sequence, its frame size, and each packet's GT row (-1: none)."""

    __slots__ = ("packets", "ht", "wd", "gt_rows")

    def __init__(self, packets, ht, wd, gt_rows):
        self.packets = packets
        self.ht = ht
        self.wd = wd
        self.gt_rows = gt_rows


def _check_prevoxelized(plan, tss: np.ndarray) -> None:
    """Raise unless every packet is on a frame time with the stored 33.3 ms window."""
    window_ms = plan.window_us * 1e-3
    off = int((frames_at(plan.times_us, tss, 0.01 * median_dt_us(tss)) < 0).sum())
    if abs(window_ms - TRAINING_WINDOW_MS) > 0.01 * TRAINING_WINDOW_MS or off:
        raise ValueError(
            "TartanEvent is evaluated on its prevoxelized voxels only, which have "
            f"{TRAINING_WINDOW_MS:.1f} ms windows on the frame times, but these packets need "
            f"{window_ms:.1f} ms windows"
            + (f" and {off} fall between frames" if off else "")
            + ". Use --event_rate_mult equal to --rgb_stride, or --event_window rgb."
        )


def _load_seq_data(
    seq: str,
    prevox_root: Path,
    cfg: DAPEVOConfig,
    plan_args: argparse.Namespace,
    scenario: str = "clean",
    base_seed: int = 1234,
) -> _SeqData:
    """Load every packet of a sequence, keeping it on the CPU.

    Frames and voxels come from `prevox_root/<seq>/{rgb,voxels}`; packets the stored
    voxels cannot serve raise. A `scenario` other than "clean" degrades each packet
    deterministically, seeded by `base_seed` and the sequence name.
    """
    seq_dir = prevox_root / seq
    rgb_dir, rgb_tss = seq_dir / "rgb", seq_dir / "images_timestamps_us.txt"
    vox_dir = seq_dir / "voxels"
    if not vox_dir.is_dir():
        raise FileNotFoundError(f"Voxel dir not found: {vox_dir}")

    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"RGB dir not found: {rgb_dir}")
    rgb_files = sorted(rgb_dir.glob("*.png"))
    if not rgb_files:
        raise FileNotFoundError(f"No .png files in {rgb_dir}")
    sample = cv2.imread(str(rgb_files[0]))
    if sample is None:
        raise RuntimeError(f"Cannot read {rgb_files[0]}")
    ht, wd = sample.shape[:2]

    tss_file = str(rgb_tss) if rgb_tss.is_file() else None
    tss = sliced_rgb_timestamps_us(str(rgb_dir), tss_file=tss_file, ext=".png")
    rate_mult = int(plan_args.event_rate_mult or 1)
    plan = plan_packets(
        tss,
        rgb_stride=int(cfg.rgb_stride),
        rgb_phase=int(cfg.rgb_phase),
        event_rate_mult=rate_mult,
        fill_missing_rgb=bool(plan_args.fill_missing_rgb),
        event_window=plan_args.event_window or "packets",
        event_dt_ms=plan_args.event_dt_ms,
    )
    print("  " + plan.summary())
    for msg in plan_warnings(plan, rgb_stride=int(cfg.rgb_stride), event_rate_mult=rate_mult):
        warnings.warn(msg, stacklevel=2)
    _check_prevoxelized(plan, tss)

    rgb_iter, _ = iter_rgb_frames(
        str(rgb_dir),
        tss_file=tss_file,
        ext=".png",
        intrinsics=TARTAN_INTRINSICS,
        indices=plan.frame[plan.frame >= 0],
        device="cpu",
    )
    stored = stored_voxel_timestamps_us(str(vox_dir), tss_file=tss_file, ext=".h5")
    vox_iter, _ = iter_voxels(
        str(vox_dir),
        tss_file=tss_file,
        ext=".h5",
        intrinsics=TARTAN_INTRINSICS,
        indices=stored_voxels_for(plan, stored),
        device="cpu",
    )
    vox_iter = (v for v, _, _ in vox_iter)

    intr = torch.as_tensor(TARTAN_INTRINSICS, dtype=torch.float32)
    windows = plan.windows()
    rgb_it = iter(rgb_iter)
    packets = []
    for p, (t, f) in enumerate(zip(plan.times_us.tolist(), plan.frame.tolist())):
        packets.append(
            SyncPacket(
                keyframe_id=p,
                rgb_frame=next(rgb_it)[0] if f >= 0 else None,
                rgb_intrinsics=intr,
                event_voxel=next(vox_iter),
                event_intrinsics=intr,
                timestamp=float(t),
                event_t_start=windows[p][1],
                event_t_end=windows[p][2],
            )
        )

    if scenario and scenario != "clean":
        sc = degr.HardScenario(scenario, seq, base_seed, n_frames=len(packets))
        for idx, pkt in enumerate(packets):
            f, v = sc.apply(pkt.rgb_frame, pkt.event_voxel, idx)
            pkt.rgb_frame = f
            pkt.event_voxel = v

    # `pose_left.txt` has one pose per frame; a packet between frames has none.
    gt_rows = frames_at(plan.times_us, tss, 0.01 * median_dt_us(tss))
    return _SeqData(packets=packets, ht=ht, wd=wd, gt_rows=gt_rows)


@torch.no_grad()
def run_sequence(
    seq: str,
    cfg: DAPEVOConfig,
    network: DAPEVONet,
    data: _SeqData,
    seq_out_dir: Optional[Path] = None,
    thresh_as_given: "tuple[str, ...]" = (),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Track one pre-loaded sequence; return (poses, tstamps, track_s).

    `track_s` is the CUDA-synchronized time spent feeding packets, minus compilation,
    so `n_fed / track_s` is the mean tracking FPS.
    """
    if not data.packets:
        raise RuntimeError(f"No packets for {seq}")

    tracker = build_tracker(
        cfg, network, data.ht, data.wd, n_packets=len(data.packets), as_given=thresh_as_given
    )

    n_fed = len(data.packets)
    print(f"  {n_fed} packets → tracking")
    packets = data.packets
    # Compile before the clock starts, as `runner.run_once` does. CUDA graph
    # recording is not dynamo time, so the subtraction below would miss it.
    warm_s = tracker.warmup()
    torch.cuda.synchronize()
    compile_s0 = dynamo_compile_seconds()
    # Host-to-device copies are timed separately: a cost of this loop, not of the tracker.
    upload_ms: list[float] = []
    timing_on = bool(cfg.profile_timing)
    t0 = perf_counter()
    for pkt in packets:
        if timing_on:
            _u0, _u1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            _u0.record()
        rgb = pkt.rgb_frame.cuda() if pkt.rgb_frame is not None else None
        vox = pkt.event_voxel.cuda()
        intr = pkt.rgb_intrinsics.cuda()
        if timing_on:
            _u1.record()
            upload_ms.append((_u0, _u1))
        tracker(tstamp=float(pkt.timestamp), rgb_image=rgb, voxel=vox, intrinsics=intr)
    torch.cuda.synchronize()
    upload_ms = [a.elapsed_time(b) for a, b in upload_ms]
    track_s = perf_counter() - t0
    # Compilation inside the loop is subtracted from the FPS, not from the component timings.
    compile_s = dynamo_compile_seconds() - compile_s0
    track_s = max(track_s - compile_s, 1e-9)
    warm = f", {compile_s + warm_s:.1f}s compile excluded" if (compile_s + warm_s) > 0.05 else ""
    print(f"  fed {n_fed} packets in {track_s:.1f}s ({n_fed / track_s:.1f} fps{warm}) → terminate")
    # Per-stage cost table.
    if timing_on:
        stats = tracker.component_timing_stats()
        if upload_ms:
            arr = np.array(upload_ms, dtype=np.float64)
            stats["upload_ms"] = {"mean_ms": float(arr.mean()), "median_ms": float(np.median(arr))}
        frame_ms = 1000.0 * track_s / max(n_fed, 1)
        # A mean well above the median means a few packets stall (e.g. a recompile).
        # `frame_ms` is a mean in both tables.
        print_component_table(stats, frame_ms, "mean_ms", title=f"  [{cfg.arch}]")
        print_component_table(stats, frame_ms, "median_ms", title=f"  [{cfg.arch}]")
        warn_if_compiled_in_loop(compile_s, n_fed)
        worst = max(
            ((s.get("mean_ms", 0.0) - s.get("median_ms", 0.0), n) for n, s in stats.items()),
            default=(0.0, ""),
        )
        if worst[0] > 1.0:
            print(
                f"  ! {worst[1]}: mean exceeds median by {worst[0]:.1f} ms/frame "
                f"-- a few packets are stalling, not a steady cost"
            )
    poses, tstamps = tracker.terminate()

    stats = tracker.cull_stats
    _LAST_CULL.clear()
    _LAST_CULL.update(stats)
    print(
        f"  culling: kept {stats['kept_rgb']}/{stats['kept_total']} RGB, "
        f"retained_rgb_fraction={stats['retained_rgb_fraction']:.3f}, "
        f"{stats['n_culled']} culled"
    )

    if seq_out_dir is not None:
        seq_out_dir.mkdir(parents=True, exist_ok=True)

    return poses, tstamps, track_s


def evaluate(args: argparse.Namespace, cfg: DAPEVOConfig, network: DAPEVONet) -> Dict:
    """Run every scene of the split `args.trials` times; save and return the metrics."""
    # Split files may contain `#` comments and blank lines.
    scenes = [
        line.split("#", 1)[0].strip()
        for line in Path(args.split).read_text(encoding="utf-8").splitlines()
    ]
    scenes = [s for s in scenes if s]
    # Unset roots come from configs/datasets/roots.yaml.
    from dapevo.datasets.paths import family_root

    prevox_root = Path(args.prevox_root) if args.prevox_root else family_root("tartan_prevox")
    data_root = Path(args.data_root) if args.data_root else family_root("tartan")
    out_dir = Path(args.output_dir)

    results: Dict[str, List[float]] = {}
    fps_results: Dict[str, List[float]] = {}
    cull_results: Dict[str, List[dict]] = {}
    all_results: List[float] = []

    # A background thread loads the next sequence to CPU while the GPU tracks the
    # current one; `.cuda()` stays on the main thread.
    load = functools.partial(
        _load_seq_data,
        prevox_root=prevox_root,
        cfg=cfg,
        plan_args=args,
        scenario=args.scenario,
        base_seed=args.base_seed,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_future: Future = pool.submit(load, scenes[0])

        for i, seq in enumerate(scenes):
            print(f"\n[{i + 1}/{len(scenes)}] {seq}")
            results[seq] = []
            fps_results[seq] = []
            cull_results[seq] = []

            seq_data: Optional[_SeqData] = None
            load_exc: Optional[Exception] = None
            try:
                seq_data = next_future.result()
            except Exception as exc:
                load_exc = exc

            # Start loading the next sequence while this one is tracked.
            if i + 1 < len(scenes):
                next_future = pool.submit(load, scenes[i + 1])

            for j in range(args.trials):
                seq_slug = seq.replace("/", "_")
                trial_tag = f"_trial{j + 1:02d}" if args.trials > 1 else ""
                seq_out_dir = out_dir / "sequences" / f"{seq_slug}{trial_tag}"

                if load_exc is not None:
                    print(f"  trial {j + 1} FAILED (load): {load_exc}")
                    if not args.continue_on_error:
                        raise load_exc
                    continue
                try:
                    poses, tstamps, track_s = run_sequence(
                        seq,
                        cfg,
                        network,
                        seq_data,
                        seq_out_dir=seq_out_dir,
                        thresh_as_given=args.keyframe_thresh_as_given,
                    )
                except Exception as exc:
                    print(f"  trial {j + 1} FAILED: {exc}")
                    if not args.continue_on_error:
                        raise
                    continue

                n = len(tstamps)
                traj_est = _make_traj_est(poses[:n], tstamps)
                if track_s > 0:
                    fps_results[seq].append(len(seq_data.packets) / track_s)
                cull_results[seq].append(dict(_LAST_CULL))

                gt_path = data_root / seq / "pose_left.txt"
                if not gt_path.is_file():
                    print(f"  GT not found: {gt_path} — skipping")
                    continue

                # Scored on the poses whose packet sits on a camera frame: GT exists
                # only there. Packets declined before initialization have no pose.
                gt_rows = _gt_rows_for(seq_data, traj_est.timestamps)
                on_gt = gt_rows >= 0
                if not on_gt.all():
                    print(
                        f"  note: {int((~on_gt).sum())} poses fall between GT frames "
                        "and are not scored"
                    )
                traj_scored = _make_traj_est(poses[:n][on_gt], tstamps[on_gt])
                traj_ref = _make_traj_ref(gt_path, gt_rows[on_gt], tstamps[on_gt])

                # Save before scoring so an unalignable trajectory can be inspected.
                if args.save_trajectory:
                    seq_out_dir.mkdir(parents=True, exist_ok=True)
                    file_interface.write_tum_trajectory_file(
                        str(seq_out_dir / "trajectory.txt"),
                        traj_est,
                    )

                try:
                    score = ate(traj_ref, traj_scored)
                except (np.linalg.LinAlgError, GeometryException) as exc:
                    print(f"  trial {j + 1} ATE FAILED ({exc}) — counting as failure in AUC")
                    if not args.continue_on_error:
                        raise
                    all_results.append(float("inf"))
                    continue
                results[seq].append(score)
                all_results.append(score)
                print(f"  trial {j + 1}: ATE = {score:.4f}")

                scene_slug = seq.replace("/", "_")
                if args.plot:
                    plot_dir = out_dir / "trajectory_plots"
                    plot_dir.mkdir(parents=True, exist_ok=True)
                    plot_trajectory(
                        traj_scored,
                        traj_ref,
                        f"TartanEvent {seq} Trial {j + 1} (ATE: {score:.03f})",
                        str(plot_dir / f"TartanEvent_{scene_slug}_Trial{j + 1:02d}.pdf"),
                        align=True,
                        correct_scale=True,
                    )

            if results[seq]:
                print(f"  {seq}: {sorted(results[seq])}")

    results_dict: Dict[str, float] = {
        f"TartanEvent/{k}": float(np.median(v)) for k, v in results.items() if v
    }
    scene_medians = [float(np.median(v)) for v in results.values() if v]
    results_dict["AVG"] = float(np.mean(scene_medians)) if scene_medians else 0.0
    results_dict["AUC"] = (
        float(np.maximum(1 - np.array(all_results), 0).mean()) if all_results else 0.0
    )

    fps_medians = [float(np.median(v)) for v in fps_results.values() if v]
    results_dict["FPS"] = float(np.mean(fps_medians)) if fps_medians else 0.0

    # Split-level culling summary.
    retained = [
        float(np.median([c["retained_rgb_fraction"] for c in v]))
        for v in cull_results.values()
        if v
    ]
    if retained:
        results_dict["retained_rgb_med"] = float(np.median(retained))
        print(
            f"\n[culling] retained_rgb (median over scenes) = "
            f"{results_dict['retained_rgb_med']:.3f}"
        )

    ts = datetime.datetime.now().strftime("%m-%d-%I%p")
    out_json = out_dir / f"results_{ts}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_config": str(args.model_config),
                "checkpoint": cfg.checkpoint or "warm_start",
                "split": str(args.split),
                "scenario": args.scenario,
                "base_seed": args.base_seed,
                "event_rate_mult": int(args.event_rate_mult or 1),
                "fill_missing_rgb": bool(args.fill_missing_rgb),
                "event_window": args.event_window or "packets",
                "event_dt_ms": args.event_dt_ms,
                "trials": args.trials,
                "scene_results": {k: v for k, v in results.items()},
                "scene_fps": {k: v for k, v in fps_results.items() if v},
                "scene_cull": {k: v for k, v in cull_results.items() if v},
                "rgb_stride": int(cfg.rgb_stride),
                "rgb_phase": int(cfg.rgb_phase) % max(1, int(cfg.rgb_stride)),
                "metrics": results_dict,
            },
            f,
            indent=2,
        )
    print(f"\n[out] saved {out_json}")

    return results_dict


def main(argv: "list[str] | None" = None) -> None:
    """Parse arguments, build the network and evaluate the split."""
    parser = argparse.ArgumentParser(
        description="Full-sequence DAPEVO evaluation on TartanEvent (mirrors DPVO/evaluate_tartan.py)."
    )
    parser.add_argument(
        "--model_config",
        type=Path,
        default=DEFAULT_MODEL_CONFIG,
        help="Model config YAML (ckpt paths, patch budgets, …; "
        "default: configs/model/dapevo.yaml).",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Root of the raw TartanEvent dataset (for pose_left.txt GT). "
        "Default: the `tartan` entry of configs/datasets/roots.yaml.",
    )
    parser.add_argument(
        "--prevox_root",
        type=str,
        default=None,
        help="Root of prevoxelized data (rgb/ + voxels/ per sequence). "
        "Default: the `tartan_prevox` entry of configs/datasets/roots.yaml.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=str(_DEFAULT_SPLIT),
        help="Split file, one <env>/<diff>/<Pxxx> per line (default: "
        "the validation set, tartan_val.txt).",
    )
    parser.add_argument(
        "--trials", type=int, default=1, help="Repeated runs per sequence (median ATE reported)."
    )
    add_packet_plan_cli_args(parser)
    # The same model flags as scripts/evaluate.py.
    add_model_cli_args(parser)
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save per-sequence trajectory PDF plots (default: on).",
    )
    parser.add_argument(
        "--save_trajectory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save per-sequence TUM trajectory .txt files (default: on).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root of the output tree (default: the repo's outputs/). "
        "Results go to <root>/tartan/<model>[_<packet settings>]"
        "[/hard_<scenario>]/.",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="Skip sequences that fail instead of crashing.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="clean",
        choices=list(degr.SCENARIOS),
        help="Hard-augmentation scenario applied to every sequence (default: clean).",
    )
    parser.add_argument(
        "--base_seed",
        type=int,
        default=1234,
        help="Base seed for reproducible hard-augmentation (default: 1234).",
    )
    args = parser.parse_args(argv)

    # Model config first, then the flags given on the command line.
    cfg = build_dapevo_cfg(args, DAPEVOConfig.from_dict(load_run_config(args.model_config)))
    args.keyframe_thresh_as_given = typed_keyframe_thresholds(args)

    out_dir = tartanevent_output_dir(
        args.model_config, packet_plan_tag(args, int(cfg.rgb_stride)), args.output_root
    )
    if args.scenario and args.scenario != "clean":
        out_dir = out_dir / f"hard_{args.scenario}"
    args.output_dir = str(out_dir)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("[config]")
    for field in dataclasses.fields(cfg):
        v = getattr(cfg, field.name)
        if v is not None and v != field.default:
            print(f"  {field.name}: {v!r}")
    print()

    torch.manual_seed(1234)

    network = build_network(cfg)
    ckpt_label = cfg.checkpoint or "warm_start"
    print(f"[network] ready  checkpoint={ckpt_label}\n")

    results = evaluate(args, cfg, network)

    print("\n[results]")
    for k, v in sorted(results.items()):
        print(f"  {k}: {v:.4f}")
