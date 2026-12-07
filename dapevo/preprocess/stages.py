"""The preprocessing stages shared by every dataset.

`voxelize` turns a sequence's frames and raw events into one voxel grid per frame;
`decompress_events` writes an uncompressed copy of a compressed `events.h5`, which online
voxelization reads faster. Dataset specifics come from its `PreprocessSpec`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import torch

from dapevo.datasets.spec import UNCOMPRESSED_EVENTS, PreprocessSpec
from dapevo.ops.voxelize import voxelize_events
from dapevo.stream.packet_plan import integration_window

# Source timestamp unit -> microseconds, which is what every window here uses.
_TS_SCALE = {"us": 1.0, "ns": 1e-3, "s": 1e6}


def numeric_stem_key(path: Path) -> int:
    """`000042.png` -> 42, so frames sort numerically rather than lexically."""
    import re

    m = re.findall(r"\d+", path.stem)
    return int(m[-1]) if m else 0


def sorted_images(img_dir: Path, glob: str = "*.png") -> List[Path]:
    return sorted(img_dir.glob(glob), key=numeric_stem_key)


def write_voxel_h5(path: Path, voxel: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = voxel.detach().cpu().numpy().astype(np.float32, copy=False)
    with h5py.File(str(path), "w") as h5:
        h5.create_dataset("voxel", data=arr, dtype=np.float32)


def write_timestamps(path: Path, values: List[float]) -> None:
    """One timestamp per line, integer-formatted when it is one."""
    with open(path, "w", encoding="utf-8") as f:
        for t in values:
            if abs(t - round(t)) < 1e-6:
                f.write(f"{int(round(t))}\n")
            else:
                f.write(f"{t:.6f}\n")


def load_frames(spec: PreprocessSpec, seq: Path):
    """`(timestamps_us, stems, frame_paths)` from `spec.image_dir` and `spec.timestamps`."""
    tss = np.loadtxt(str(seq / spec.timestamps), dtype=np.float64)
    if tss.ndim == 0:
        tss = tss.reshape(1)
    tss = tss * _TS_SCALE[spec.ts_unit]

    imgs = sorted_images(seq / spec.image_dir, spec.image_glob)
    n = min(len(imgs), int(tss.shape[0]))
    if n == 0:
        raise RuntimeError(f"No frames / timestamps found under {seq}")
    tss, imgs = tss[:n], imgs[:n]
    if len(imgs) < 2:
        raise ValueError(f"Need >= 2 frames, got {len(imgs)}")
    return tss, [p.stem for p in imgs], imgs


def voxelize(spec: PreprocessSpec, args: argparse.Namespace, seq: Path, out_dir: Path) -> None:
    """Write `<out_dir>/<vox_dir>/<stem>.h5` per frame, the timestamp files and RGB symlinks."""
    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"CUDA not available, falling back to cpu (requested: {args.device})")

    out_vox = out_dir / spec.vox_dir
    out_vox.mkdir(parents=True, exist_ok=True)

    tss, stems, imgs = load_frames(spec, seq)
    num_frames = len(stems)
    dt_us = float(np.median(np.diff(tss)))

    src = spec.event_source(spec, args, seq)
    H, W = src.H, src.W

    print(
        f"{spec.label}: {seq.name}  {num_frames} frames  {H}x{W}  "
        f"dt={dt_us / 1e3:.3f} ms  device={device}"
    )

    written = skipped = 0
    ts_written: List[float] = []
    rgb_written: List[Tuple[Path, float]] = []

    try:
        for i in range(num_frames):
            t_start, t_end = integration_window(tss, i, dt_us)
            if t_start >= t_end:
                skipped += 1
                continue

            t_i_us = float(tss[i])
            out_path = out_vox / f"{stems[i]}.h5"
            if out_path.exists() and not args.overwrite:
                ts_written.append(t_i_us)
                if imgs:
                    rgb_written.append((imgs[i], t_i_us))
                written += 1
                continue

            ev = src.events_in_window(t_start, t_end)
            n_ev = 0 if ev is None else int(ev.ts_us.shape[0])
            if n_ev < 2 or ev.ts_us[-1] == ev.ts_us[0]:
                voxel = torch.zeros(int(args.nbins), H, W, dtype=torch.float32)
            else:
                voxel = voxelize_events(
                    xs=ev.xs,
                    ys=ev.ys,
                    ts=ev.ts_us,
                    ps=ev.ps,
                    h=H,
                    w=W,
                    nbins=int(args.nbins),
                    device=device,
                )
            write_voxel_h5(out_path, voxel)
            if device != "cpu":
                torch.cuda.empty_cache()
            ts_written.append(t_i_us)
            if imgs:
                rgb_written.append((imgs[i], t_i_us))
            written += 1
            if int(args.progress_every) > 0 and written % int(args.progress_every) == 0:
                print(f"  written {written} voxels (skipped {skipped}) ...")
    finally:
        src.close()

    if spec.rgb_link_dir and rgb_written:
        out_rgb = out_dir / spec.rgb_link_dir
        out_rgb.mkdir(parents=True, exist_ok=True)
        for src_img, _ in rgb_written:
            dst = out_rgb / src_img.name
            if not dst.exists():
                dst.symlink_to(src_img.resolve())
        write_timestamps(out_dir / "images_timestamps_us.txt", [t for _, t in rgb_written])

    write_timestamps(out_dir / "event_timestamps_us.txt", ts_written)

    print(f"Done. written={written} skipped={skipped}  -> {out_dir}")
    if written == 0:
        raise RuntimeError("No voxels written — check the sequence path.")


def write_uncompressed_events(
    src: Path, dst: Path, group: str = "events", block: int = 1 << 25
) -> None:
    """Copy the event HDF5 `src` into `dst` without compression, block by block."""
    import hdf5plugin  # noqa: F401  registers the Blosc filter the source uses

    part = dst.with_name(dst.name + ".part")
    with h5py.File(str(src), "r") as fi, h5py.File(str(part), "w") as fo:
        go = fo.create_group(group)
        for name, d in fi[group].items():
            if d.ndim == 0:
                go.create_dataset(name, data=d[()])
                continue
            out = go.create_dataset(name, shape=d.shape, dtype=d.dtype)
            for i in range(0, d.shape[0], block):
                out[i : i + block] = d[i : i + block]
    part.rename(dst)


def decompress_events(
    spec: PreprocessSpec, args: argparse.Namespace, seq: Path, out_dir: Path
) -> None:
    """`events.h5` -> `events_uncompressed.h5`, beside it."""
    dst = out_dir / UNCOMPRESSED_EVENTS
    if dst.exists() and not args.overwrite:
        print(f"{spec.label}: {seq.name} already has {dst.name}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{spec.label}: {seq.name}  writing {dst} ...")
    write_uncompressed_events(seq / "events.h5", dst)
    print(f"Done. {dst.stat().st_size / 1e9:.1f} GB")


# Stage name -> implementation. `undistort` and `events_h5` are supplied by the
# datasets that need them, via `PreprocessSpec.stage_impls`.
STAGES = {"voxelize": voxelize, "decompress_events": decompress_events}


if __name__ == "__main__":
    # For event files outside the registered datasets, e.g. a custom sequence's:
    #   python -m dapevo.preprocess.stages events.h5 events_uncompressed.h5
    import sys

    write_uncompressed_events(Path(sys.argv[1]), Path(sys.argv[2]))
