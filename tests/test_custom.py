"""`--dataset custom`: a plain recording, undistorted as it is read.

The GPU test runs `scripts/evaluate.py` end to end and needs the downloaded checkpoints.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from dapevo.datasets import custom
from dapevo.stream.undistortion import frame_maps, new_camera_matrix, read_calib

pytest.importorskip("cv2")
pytest.importorskip("h5py")

_REPO = Path(__file__).resolve().parents[1]
H, W, N = 180, 240, 24
PINHOLE = f"{W} {W} {W / 2} {H / 2}"
RADTAN = PINHOLE + " -0.2 0.05 0.001 0.001"


def _sequence(
    tmp_path: Path, calib: str = PINHOLE, *, events: bool = True, frames: str = "images"
) -> Path:
    """A moving texture with matching timestamps, a calibration and random events."""
    import cv2
    import h5py

    seq = tmp_path / "seq"
    (seq / frames).mkdir(parents=True)
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 255, (H + 40, W + 40, 3), dtype=np.uint8)
    for i in range(N):
        cv2.imwrite(str(seq / frames / f"frame_{i:04d}.png"), texture[i : i + H, i : i + W])
    tss_us = np.arange(N, dtype=np.float64) * 33_000.0
    np.savetxt(seq / "timestamps.txt", tss_us, fmt="%.0f")
    (seq / "calib.txt").write_text(calib)
    if events:
        m = 300_000
        with h5py.File(seq / "events.h5", "w") as f:
            g = f.create_group("events")
            g["x"] = rng.integers(0, W, m).astype(np.uint16)
            g["y"] = rng.integers(0, H, m).astype(np.uint16)
            g["t"] = np.sort(rng.uniform(0, tss_us[-1], m)).astype(np.int64)
            g["p"] = rng.integers(0, 2, m).astype(np.uint8)
    return seq


def _args(seq: Path, model: str = "dapevo", *extra: str):
    from dapevo.evaluation.cli import parse_eval_args

    args = parse_eval_args(
        custom.EVAL_SPEC,
        ["--sequence", str(seq), "--model_config", f"configs/model/{model}.yaml", *extra],
    )
    args.inputs.needs_events = model == "dapevo"
    return args


def test_calib_must_be_four_or_eight_values(tmp_path):
    (tmp_path / "calib.txt").write_text("100 100 50")
    with pytest.raises(ValueError, match="fx fy cx cy"):
        read_calib(tmp_path / "calib.txt")


def test_pinhole_calib_is_used_as_is(tmp_path):
    args = _args(_sequence(tmp_path))
    custom.EVAL_SPEC.prepare(args)
    assert args.intrinsics == [W, W, W / 2, H / 2]
    assert args.inputs.rgb_remap is None and args.inputs.event_lut is None


def test_frames_are_read_from_img_without_images(tmp_path):
    args = _args(_sequence(tmp_path, frames="img"))
    custom.EVAL_SPEC.prepare(args)
    assert Path(args.rgb_dir).name == "img"

    (Path(args.sequence) / "img").rename(Path(args.sequence) / "frames")
    with pytest.raises(FileNotFoundError, match="images/ or img/"):
        custom.EVAL_SPEC.prepare(_args(Path(args.sequence)))


def test_radtan_calib_undistorts_frames_and_events(tmp_path):
    args = _args(_sequence(tmp_path, RADTAN))
    custom.EVAL_SPEC.prepare(args)
    k, d = read_calib(Path(args.sequence) / "calib.txt")
    k_new, _ = new_camera_matrix(k, d, W, H, 0.0)
    assert np.allclose(args.intrinsics, [k_new[0, 0], k_new[1, 1], k_new[0, 2], k_new[1, 2]])
    assert args.inputs.event_lut.shape == (H, W, 2)


def test_equidistant_calib_uses_the_fisheye_model(tmp_path):
    import cv2

    args = _args(
        _sequence(tmp_path, PINHOLE + " -0.03 -0.006 0.0009 -0.0003"),
        "dapevo",
        "--distortion_model",
        "equidistant",
    )
    custom.EVAL_SPEC.prepare(args)
    k, d = read_calib(Path(args.sequence) / "calib.txt")
    k_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        k, d, (W, H), np.eye(3), balance=0
    )
    assert np.allclose(args.intrinsics, [k_new[0, 0], k_new[1, 1], k_new[0, 2], k_new[1, 2]])


def test_packets_carry_undistorted_frames(tmp_path):
    import cv2

    from dapevo.evaluation.cli import build_dapevo_cfg
    from dapevo.stream.synchronizer import build_packets

    seq = _sequence(tmp_path, RADTAN)
    args = _args(seq)
    custom.EVAL_SPEC.prepare(args)
    args.inputs.event_source_factory = custom.EVAL_SPEC.event_source_factory
    packets = build_packets(args, build_dapevo_cfg(args))
    assert len(packets) == N

    k, d = read_calib(seq / "calib.txt")
    k_new, _ = new_camera_matrix(k, d, W, H, 0.0)
    mx, my = frame_maps(k, d, k_new, W, H)
    raw = cv2.imread(str(seq / "images" / "frame_0005.png"))
    expected = torch.from_numpy(cv2.remap(raw, mx, my, cv2.INTER_CUBIC)).permute(2, 0, 1)
    assert torch.equal(packets[5].rgb_frame.cpu(), expected)
    assert all(bool(p.event_voxel.abs().sum() > 0) for p in packets[1:])


def test_events_are_required_by_the_fused_model_only(tmp_path):
    seq = _sequence(tmp_path, events=False)
    with pytest.raises(FileNotFoundError, match="dpvo.yaml"):
        custom.EVAL_SPEC.prepare(_args(seq, "dapevo"))
    custom.EVAL_SPEC.prepare(_args(seq, "dpvo"))


def test_ns_groundtruth_is_rewritten_in_us(tmp_path):
    seq = _sequence(tmp_path)
    np.savetxt(seq / "groundtruth.txt", [[2_000_000_000.0, 1, 2, 3, 0, 0, 0, 1]])
    args = _args(seq, "dapevo", "--time_unit", "ns")
    args.output_dir = tmp_path
    gt = custom.EVAL_SPEC.resolve_gt(args, seq)
    assert np.loadtxt(gt)[0] == pytest.approx(2_000_000.0)


def _checkpoint(model: str) -> Path:
    path = _REPO / "checkpoints" / f"{model}.pth"
    if not path.is_file():
        pytest.skip(f"{path} not downloaded")
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "model,calib,events",
    [
        ("dpvo", PINHOLE, False),
        ("dapevo", RADTAN, True),
    ],
)
def test_evaluate_writes_a_trajectory(tmp_path, model, calib, events):
    _checkpoint(model)
    seq = _sequence(tmp_path, calib, events=events)
    out = tmp_path / "out"
    r = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--dataset",
            "custom",
            "--sequence",
            str(seq),
            "--model_config",
            f"configs/model/{model}.yaml",
            "--no_gt",
            "--no-plot",
            "--keyframe_thresh",
            "2",
            "--output_root",
            str(out),
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r.returncode == 0, r.stdout + r.stderr

    trajs = list(out.rglob("trajectory_*.txt"))
    assert len(trajs) == 1
    rows = np.loadtxt(trajs[0], ndmin=2)
    assert rows.shape[1] == 8 and 0 < len(rows) <= N
    assert np.allclose(np.linalg.norm(rows[:, 4:], axis=1), 1.0, atol=1e-3)
