"""Lazy loaders for RGB frames, prevoxelized voxels and on-the-fly voxelized events.

Files are sorted numerically, so `..._2.png` precedes `..._10.png`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch


@dataclass(frozen=True)
class StreamStats:
    """Number of items a stream yields."""

    total_files: int


_NUM_RE = re.compile(r"(\d+)")


def _numeric_sort_key(p: Path) -> int:
    """Sort key: the last integer group in the filename stem (`image_0_180.png` -> 180)."""
    nums = _NUM_RE.findall(p.stem)
    if not nums:
        raise ValueError(f"Cannot extract numeric index from filename: {p.name}")
    return int(nums[-1])


def _sorted_files(root: Path, ext: str) -> List[Path]:
    """List `root/*{ext}` in numeric (not lexicographic) order."""
    return sorted(root.glob(f"*{ext}"), key=_numeric_sort_key)


def _load_timestamps(tss_file: Optional[str], n: int) -> np.ndarray:
    """Load a 1-D timestamp file, or return `range(n)` when there is none."""
    if tss_file is None:
        return np.arange(n, dtype=np.float64)
    tss = np.loadtxt(tss_file).astype(np.float64)
    if tss.ndim != 1:
        tss = tss.reshape(-1)
    # A timestamp file may be shorter than the file list; callers then truncate
    # `files` to the returned length.
    return tss[:n] if tss.shape[0] >= n else tss


def _read_image_tensor(path: Path, remap=None) -> torch.Tensor:
    """Read an image as a CHW uint8 tensor, resampled through `remap = (map_x, map_y)` if given."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if remap is not None:
        # Cubic, as in the offline undistort stages.
        img = cv2.remap(img, remap[0], remap[1], cv2.INTER_CUBIC)
    return torch.from_numpy(img).permute(2, 0, 1)


def _read_voxel_tensor(path: Path, dataset_key: str = "voxel") -> torch.Tensor:
    """Read dataset `dataset_key` from an HDF5 voxel grid file."""
    with h5py.File(str(path), "r") as h5:
        if dataset_key not in h5:
            raise KeyError(f"Missing dataset {dataset_key!r} in {path}")
        arr = h5[dataset_key][:]
    return torch.from_numpy(arr)


def sliced_rgb_timestamps_us(
    rgb_dir: str,
    *,
    tss_file: Optional[str],
    ext: str,
    start_index: int = 0,
    ts_scale: float = 1.0,
) -> np.ndarray:
    """RGB timestamps (us) from `start_index` on, as `iter_rgb_frames` sees them.

    `ts_scale` multiplies the loaded timestamps (1e-3 turns ns into us).
    """
    files = _sorted_files(Path(rgb_dir), ext)
    tss = _load_timestamps(tss_file, len(files))
    if tss_file is not None and float(ts_scale) != 1.0:
        tss = tss * float(ts_scale)
    n_keep = min(len(files), int(tss.shape[0]))
    if start_index < 0 or (n_keep and start_index >= n_keep):
        raise ValueError(f"start_index={start_index} out of range for {n_keep} RGB frames")
    return tss[:n_keep][int(start_index) :]


def iter_rgb_frames(
    rgb_dir: str,
    *,
    tss_file: Optional[str],
    ext: str,
    intrinsics: Iterable[float],
    start_index: int = 0,
    indices: Optional[Sequence[int]] = None,
    ts_scale: float = 1.0,
    device: Optional[str] = None,
    remap: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[Iterator[Tuple[torch.Tensor, torch.Tensor, float]], StreamStats]:
    """Lazily yield `(image_chw uint8, intrinsics_4, ts_us)`.

    Yields the frames from `start_index` on, or only those at `indices` (counted from
    `start_index`). `ts_scale` multiplies the loaded timestamps, `remap` undistorts each
    frame (`undistortion.frame_maps`), and `device` defaults to CUDA when available.
    """
    files = _sorted_files(Path(rgb_dir), ext)
    tss = sliced_rgb_timestamps_us(
        rgb_dir, tss_file=tss_file, ext=ext, start_index=start_index, ts_scale=ts_scale
    )
    files = files[int(start_index) : int(start_index) + len(tss)]
    if indices is not None:
        idx = np.asarray(indices, dtype=np.int64)
        files, tss = [files[i] for i in idx], tss[idx]

    intr = torch.as_tensor(list(intrinsics), dtype=torch.float32)
    if intr.numel() != 4:
        raise ValueError(f"intrinsics must have 4 values (fx,fy,cx,cy), got {intr.numel()}")

    _device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    def _gen() -> Iterator[Tuple[torch.Tensor, torch.Tensor, float]]:
        for ts_us, path in zip(tss.tolist(), files):
            image = _read_image_tensor(path, remap)
            yield image.to(_device), intr.clone().to(_device), float(ts_us)

    return _gen(), StreamStats(total_files=len(files))


def stored_voxel_timestamps_us(vox_dir: str, *, tss_file: Optional[str], ext: str) -> np.ndarray:
    """Timestamps (us) of the stored voxel files in `vox_dir`, in file order."""
    files = _sorted_files(Path(vox_dir), ext)
    tss = _load_timestamps(tss_file, len(files))
    return tss[: min(len(files), int(tss.shape[0]))]


def iter_voxels(
    vox_dir: str,
    *,
    tss_file: Optional[str],
    ext: str,
    intrinsics: Iterable[float],
    indices: Optional[Sequence[int]] = None,
    device: Optional[str] = None,
    dataset_key: str = "voxel",
) -> Tuple[Iterator[Tuple[torch.Tensor, torch.Tensor, float]], StreamStats]:
    """Lazily yield `(voxel_chw, intrinsics_4, ts_us)` from per-frame HDF5 voxel files.

    All of them, or only those at `indices`.
    """
    files = _sorted_files(Path(vox_dir), ext)
    tss = stored_voxel_timestamps_us(vox_dir, tss_file=tss_file, ext=ext)
    files = files[: len(tss)]
    if indices is not None:
        idx = np.asarray(indices, dtype=np.int64)
        files, tss = [files[i] for i in idx], tss[idx]

    intr_list = list(intrinsics)
    if len(intr_list) != 4:
        raise ValueError(f"intrinsics must have 4 values (fx,fy,cx,cy), got {len(intr_list)}")
    intr = torch.as_tensor(intr_list, dtype=torch.float32)

    _device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    def _gen() -> Iterator[Tuple[torch.Tensor, torch.Tensor, float]]:
        for ts_us, path in zip(tss.tolist(), files):
            voxel = _read_voxel_tensor(path, dataset_key)
            yield voxel.to(_device), intr.clone().to(_device), float(ts_us)

    return _gen(), StreamStats(total_files=len(files))


def iter_voxels_online(
    event_source,
    *,
    windows: List[Tuple[float, float, float]],
    intrinsics: Iterable[float],
    nbins: int,
    device: Optional[str] = None,
) -> Tuple[Iterator[Tuple[torch.Tensor, torch.Tensor, float]], StreamStats]:
    """Yield `(voxel_chw, intrinsics_4, label_us)` by voxelizing raw events per window.

    `windows` is a list of `(label_us, t_start_us, t_end_us)`; a window without events
    yields a zero voxel.
    """
    # Use the CUDA voxelization kernel when the extension is built, else the torch one.
    import importlib.util

    if importlib.util.find_spec("dapevo.cuda_voxelize") is not None:
        from dapevo.ops.voxelize import voxelize_events as _voxelize
    else:
        from dapevo.stream.voxelization import to_voxel_grid as _voxelize

    intr_list = list(intrinsics)
    if len(intr_list) != 4:
        raise ValueError(f"intrinsics must have 4 values (fx,fy,cx,cy), got {len(intr_list)}")
    intr = torch.as_tensor(intr_list, dtype=torch.float32)

    _device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    vox_device = str(_device)
    H, W = int(event_source.H), int(event_source.W)

    def _gen() -> Iterator[Tuple[torch.Tensor, torch.Tensor, float]]:
        for label_us, t0_us, t1_us in windows:
            raw = event_source.events_in_window(float(t0_us), float(t1_us))
            if raw is None:
                voxel = torch.zeros(int(nbins), H, W, dtype=torch.float32)
            else:
                voxel = _voxelize(
                    raw.xs, raw.ys, raw.ts_us, raw.ps, H, W, int(nbins), device=vox_device
                )
            yield voxel.to(_device), intr.clone().to(_device), float(label_us)

    return _gen(), StreamStats(total_files=len(windows))
