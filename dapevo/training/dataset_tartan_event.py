"""TartanEvent training dataset: clips of RGB, event voxels, depth and pose.

Layout:
  <data_root>/<scene>/<level>/<P00X>/
      image_left/*.png, depth_left/*.npy, pose_left.txt (NED)
  <prevox_root>/<scene>/<level>/<P00X>/
      voxels/*.h5                    # dataset "voxel", shape (V, H, W)

Each sample: images (N, 3, H, W) BGR in [0, 255], voxels (N, V, H, W), poses (N, 7)
(tx ty tz qx qy qz qw), disps (N, H, W) and intrinsics (N, 4). Poses and depth follow
the DPVO/DEVO training convention (axis permutation, depth scaled by 1/5).
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import h5py
import hdf5plugin  # noqa: F401  registers the Blosc filter used by events.h5
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from dapevo.datasets.tartan import NED_TO_XYZ_PERM, TARTAN_INTRINSICS
from dapevo.ops.lietorch import SE3 as DevoSE3
from dapevo.training import flow_ops as devo_pops

from .augmentation import TartanEventAugmentor

# Depths and translations are divided by this, as in the DPVO/DEVO trainers.
DEPTH_SCALE = 5.0


def _stem_index(p: Path) -> int:
    m = re.findall(r"\d+", p.stem)
    return int(m[-1]) if m else -1


def _list_voxels(seq_dir: Path, subdir: str = "voxels") -> List[Path]:
    return sorted((seq_dir / subdir).glob("*.h5"), key=_stem_index)


def _list_images(seq_dir: Path) -> List[Path]:
    return sorted((seq_dir / "image_left").glob("*.png"), key=_stem_index)


def _list_depths(seq_dir: Path) -> List[Path]:
    return sorted((seq_dir / "depth_left").glob("*.npy"), key=_stem_index)


def _read_voxel(path: Path, dataset: str = "voxel") -> np.ndarray:
    with h5py.File(str(path), "r") as h5:
        return np.asarray(h5[dataset][:], dtype=np.float32)


def _read_depth(path: Path) -> np.ndarray:
    depth = np.load(path).astype(np.float32) / DEPTH_SCALE
    depth = np.where(np.isfinite(depth), depth, 1.0)
    return depth


def _load_poses(seq_dir: Path) -> np.ndarray:
    poses = np.loadtxt(str(seq_dir / "pose_left.txt"), dtype=np.float32)
    poses = poses[:, NED_TO_XYZ_PERM]
    poses[:, :3] /= DEPTH_SCALE
    return poses


def _compute_distance_matrix_flow(
    poses_np: np.ndarray, disps_coarse: np.ndarray, intrinsics_np: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """Mean induced optical-flow magnitude for every frame pair, as an `(N, N)` matrix.

    Adapted from DEVO's `rgbd_utils.compute_distance_matrix_flow`. `poses_np` is `(N, 7)`
    camera-to-world; `disps_coarse` is already subsampled.
    """
    N = poses_np.shape[0]
    poses_t = torch.from_numpy(poses_np).to(device).float()[None]
    poses = DevoSE3(poses_t).inv()
    disps = torch.from_numpy(disps_coarse).to(device).float()[None]
    intrinsics = torch.from_numpy(intrinsics_np).to(device).float()[None]

    ii_full, jj_full = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    ii_full = ii_full.reshape(-1).to(device)
    jj_full = jj_full.reshape(-1).to(device)

    matrix = np.zeros((N, N), dtype=np.float32)
    s = 2048
    MAX_FLOW = 100.0

    for i in range(0, ii_full.shape[0], s):
        flow1, val1 = devo_pops.induced_flow(
            poses, disps, intrinsics, ii_full[i : i + s], jj_full[i : i + s]
        )
        flow2, val2 = devo_pops.induced_flow(
            poses, disps, intrinsics, jj_full[i : i + s], ii_full[i : i + s]
        )
        flow = torch.stack([flow1, flow2], dim=2)
        val = torch.stack([val1, val2], dim=2)
        mag = flow.norm(dim=-1).clamp(max=MAX_FLOW)
        mag = mag.view(mag.shape[1], -1)
        val = val.view(val.shape[1], -1)
        mag = (mag * val).mean(-1) / val.mean(-1).clamp(min=1e-6)
        mag[val.mean(-1) < 0.7] = np.inf

        i1 = ii_full[i : i + s].cpu().numpy()
        j1 = jj_full[i : i + s].cpu().numpy()
        matrix[i1, j1] = mag.cpu().numpy()

    return matrix


class SequenceInfo:
    __slots__ = (
        "seq_dir",
        "rgb_paths",
        "depth_paths",
        "voxel_paths",
        "poses",
        "flow_graph",
        "cache_path",
    )

    def __init__(self, seq_dir, rgb_paths, depth_paths, voxel_paths, poses, cache_path):
        self.seq_dir = seq_dir
        self.rgb_paths = rgb_paths
        self.depth_paths = depth_paths
        self.voxel_paths = voxel_paths
        self.poses = poses
        self.flow_graph: Optional[np.ndarray] = None
        self.cache_path = cache_path


class TartanEventDataset(Dataset):
    """Clips of `n_frames` synchronized (rgb, voxel, depth, pose) frames, sampled as in DPVO."""

    def __init__(
        self,
        data_root: str | Path,
        prevox_root: str | Path,
        train_split: Optional[str | Path] = None,
        *,
        n_frames: int = 15,
        fmin: float = 16.0,
        fmax: float = 72.0,
        crop_size: Tuple[int, int] = (480, 640),
        augment: bool = True,
        cache_dir: Optional[str | Path] = None,
        device_for_graph: str = "cpu",
        flow_graph_coarsen: int = 16,
        mode: str = "joint",
        evt_subdir: str = "voxels",
        evt_dataset: str = "voxel",
    ):
        self.data_root = Path(data_root)
        self.prevox_root = Path(prevox_root)
        # Per-frame event tensors on disk: subdirectory and HDF5 dataset name.
        self.evt_subdir = str(evt_subdir)
        self.evt_dataset = str(evt_dataset)
        self.n_frames = int(n_frames)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        # Skip loading a modality the network will not consume.
        mode = str(mode).lower()
        if mode not in ("joint", "rgb_only", "event_only"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.load_rgb = mode != "event_only"
        self.load_evt = mode != "rgb_only"
        self.augmentor = TartanEventAugmentor(crop_size=crop_size) if augment else None
        self.cache_dir = Path(cache_dir) if cache_dir else (self.prevox_root / "frame_graphs")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device_for_graph = device_for_graph
        self.flow_graph_coarsen = int(flow_graph_coarsen)

        seq_keys = self._load_split(train_split) if train_split else self._discover_all_sequences()

        self.sequences: List[SequenceInfo] = []
        self.index: List[Tuple[int, int]] = []  # (seq_idx, start_frame)
        for key in seq_keys:
            seq = self._build_sequence_info(key)
            if seq is None:
                continue
            self.sequences.append(seq)
            # Every frame but the last is a valid clip start.
            usable = max(0, len(seq.voxel_paths) - 1)
            for start in range(usable):
                self.index.append((len(self.sequences) - 1, start))

        # As in DPVO, frame graphs are built once here and cached; workers only read them.
        for seq in tqdm(self.sequences, desc="[data] frame graphs"):
            self._ensure_flow_graph(seq)

    # Discovery

    def _load_split(self, split_path: str | Path) -> List[str]:
        out = []
        with open(split_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                out.append(line)
        return out

    def _discover_all_sequences(self) -> List[str]:
        # Every <scene>/<level>/<P00X> under prevox_root with an event subdir, as relative keys.
        keys: List[str] = []
        for vox_dir in self.prevox_root.glob("*/*/*"):
            if (vox_dir / self.evt_subdir).is_dir():
                keys.append(str(vox_dir.relative_to(self.prevox_root)))
        keys.sort()
        return keys

    def _build_sequence_info(self, key: str) -> Optional[SequenceInfo]:
        prevox_seq = self.prevox_root / key
        data_seq = self.data_root / key

        voxel_paths = _list_voxels(prevox_seq, self.evt_subdir)
        rgb_paths = _list_images(data_seq)
        depth_paths = _list_depths(data_seq)
        pose_file = data_seq / "pose_left.txt"

        if len(voxel_paths) < self.n_frames + 1 or not pose_file.exists():
            return None
        if len(rgb_paths) == 0 or len(depth_paths) == 0:
            return None

        # Pair voxels with rgb / depth / pose by frame index.
        voxel_stems = [_stem_index(p) for p in voxel_paths]
        rgb_by_stem = {_stem_index(p): p for p in rgb_paths}
        depth_by_stem = {_stem_index(p): p for p in depth_paths}
        poses_all = _load_poses(data_seq)

        kept_rgb, kept_depth, kept_vox, kept_poses = [], [], [], []
        for s, vp in zip(voxel_stems, voxel_paths):
            if s in rgb_by_stem and s in depth_by_stem and s < poses_all.shape[0]:
                kept_rgb.append(rgb_by_stem[s])
                kept_depth.append(depth_by_stem[s])
                kept_vox.append(vp)
                kept_poses.append(poses_all[s])
        if len(kept_vox) < self.n_frames + 1:
            return None

        cache_path = self.cache_dir / (key.replace("/", "__") + ".pkl")
        return SequenceInfo(
            seq_dir=key,
            rgb_paths=kept_rgb,
            depth_paths=kept_depth,
            voxel_paths=kept_vox,
            poses=np.stack(kept_poses, axis=0).astype(np.float32),
            cache_path=cache_path,
        )

    # Frame graph

    def _ensure_flow_graph(self, seq: SequenceInfo) -> dict:
        if seq.flow_graph is not None:
            return seq.flow_graph

        if seq.cache_path.exists():
            with open(seq.cache_path, "rb") as fh:
                cached = pickle.load(fh)
            # A cached graph with a different node count is stale; recompute it.
            if len(cached) == len(seq.voxel_paths):
                seq.flow_graph = cached
                return seq.flow_graph

        graph = self._compute_flow_graph(seq)
        with open(seq.cache_path, "wb") as fh:
            pickle.dump(graph, fh)
        seq.flow_graph = graph
        return graph

    def _compute_flow_graph(self, seq: SequenceInfo) -> dict:
        f = self.flow_graph_coarsen
        disps = []
        for dp in seq.depth_paths:
            d = _read_depth(dp)
            d_coarse = d[f // 2 :: f, f // 2 :: f]
            d_coarse = np.where(d_coarse < 0.01, d_coarse.mean(), d_coarse)
            disps.append(1.0 / d_coarse)
        disps = np.stack(disps, axis=0).astype(np.float32)
        intrinsics_per_frame = np.tile(TARTAN_INTRINSICS / f, (len(disps), 1))

        mat = f * _compute_distance_matrix_flow(
            seq.poses, disps, intrinsics_per_frame, device=self.device_for_graph
        )
        graph = {}
        for i in range(mat.shape[0]):
            j = np.where(mat[i] < 256.0)[0]
            graph[i] = (j, mat[i, j])
        return graph

    # Sampling

    def _sample_indices(self, seq: SequenceInfo, start: int) -> List[int]:
        """Greedy walk through the flow graph, as in DPVO's training sampler."""
        graph = self._ensure_flow_graph(seq)
        N = len(seq.voxel_paths)
        inds = [start]
        ix = start
        while len(inds) < self.n_frames:
            k = (graph[ix][1] > self.fmin) & (graph[ix][1] < self.fmax)
            frames = graph[ix][0][k]
            if np.count_nonzero(frames[frames > ix]):
                ix = int(np.random.choice(frames[frames > ix]))
            elif ix + 1 < N:
                ix = ix + 1
            elif np.count_nonzero(frames):
                ix = int(np.random.choice(frames))
            inds.append(ix)
        return inds

    # IO

    def _load_clip(self, seq: SequenceInfo, inds: List[int]):
        # Depth, pose and intrinsics are always loaded; RGB and voxels only if consumed.
        images = None
        if self.load_rgb:
            images = np.stack(
                [cv2.imread(str(seq.rgb_paths[i]), cv2.IMREAD_COLOR) for i in inds],
                axis=0,
            ).astype(np.float32)
        voxels = None
        if self.load_evt:
            voxels = np.stack(
                [_read_voxel(seq.voxel_paths[i], self.evt_dataset) for i in inds], axis=0
            )
        depths = np.stack([_read_depth(seq.depth_paths[i]) for i in inds], axis=0)
        poses = seq.poses[inds]
        intrinsics = np.tile(TARTAN_INTRINSICS, (len(inds), 1))
        return images, voxels, depths, poses, intrinsics

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        seq_idx, start = self.index[idx]
        seq = self.sequences[seq_idx]

        inds = self._sample_indices(seq, start)
        images_np, voxels_np, depths_np, poses_np, intrinsics_np = self._load_clip(seq, inds)

        # A skipped modality stays None through augmentation.
        images = (
            torch.from_numpy(images_np).permute(0, 3, 1, 2).contiguous().float()
            if images_np is not None
            else None
        )
        voxels = torch.from_numpy(voxels_np).float() if voxels_np is not None else None
        depths = torch.from_numpy(depths_np).float()
        disps = 1.0 / depths.clamp(min=1e-3)
        poses = torch.from_numpy(poses_np).float()
        intrinsics = torch.from_numpy(intrinsics_np).float()

        if self.augmentor is not None:
            images, voxels, depths, poses, intrinsics = self.augmentor(
                images, voxels, poses, depths, intrinsics
            )
            disps = 1.0 / depths.clamp(min=1e-3)

        # Per-clip scale normalization, as in DPVO.
        q = torch.quantile(disps, 0.98)
        s = 0.7 * q
        disps = disps / s
        poses[..., :3] = poses[..., :3] * s

        # Empty placeholders keep the tuple shape stable for default collate.
        if images is None:
            images = torch.zeros(0)
        if voxels is None:
            voxels = torch.zeros(0)

        return images, voxels, poses, disps, intrinsics, seq.seq_dir
