"""DAPEVO inference tracker: one patch graph and a windowed bundle-adjustment loop.

Follows the DPVO tracker. Each frame contributes M patches, each with an RGB and an
event descriptor at the same pixel; the update operator gates the two correlations.

Buffers, all on the GPU (imap_/gmap_ slots are n % pmem, pyramid slots n % mem):
    pg.poses_             (N, 7)                world-to-camera SE3 (tx ty tz qx qy qz qw)
    pg.patches_           (N, M, 3, 3, 3)       (x, y, inverse depth) per patch cell
    pg.intrinsics_        (N, 4)                intrinsics / RES
    has_rgb_, has_evt_    (N,)                  modality flags, mirrored on the host
    imap_                 (pmem, M, DIM)        fused per-patch context
    gmap_, gmap_evt_      (pmem, M, 128, 3, 3)  RGB / event matching descriptors
    fmap{1,2}_{rgb,evt}_  (1, mem, h, w, 128)   pyramids at stride 1 and 4, channels-last
    pg.ii, pg.jj, pg.kk   (E,)                  edges

An edge is (ii, jj, kk): kk is a global patch index (frame kk // M), ii = ix[kk] its
source frame and jj the target frame. Patch coordinates are feature-map pixels (image
pixels / RES). Culling renumbers the graph, so do not keep an edge or frame index
across packets.

`DPVOTracker` at the end is the RGB-only baseline (`arch: dpvo`).
"""

from __future__ import annotations

import functools
import logging
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from dapevo.config import DAPEVOConfig
from dapevo.models import projective_ops as pops
from dapevo.models.geom import flatmeshgrid
from dapevo.models.layout import AggLayout
from dapevo.models.patchgraph import PatchGraph
from dapevo.ops import altcorr, fastba, lietorch
from dapevo.ops.lietorch import SE3

# torch.compile graph-breaks around the CUDA extensions, as intended; silence the notices.
warnings.filterwarnings(
    "ignore", message=r"Dynamo does not know how to trace the builtin `dapevo\."
)
warnings.filterwarnings("ignore", message=r"The CUDA Graph is empty")
warnings.filterwarnings("ignore", message=r"\s*Online softmax is disabled on the fly")
logging.getLogger("torch._inductor.compile_fx.__perf_hints").setLevel(logging.ERROR)

# (tracker class, H, W) already warmed up in this process; see `warmup`.
_WARMED: set = set()

# `torch.cuda.amp.autocast` is deprecated; the device-typed form exists since torch 2.0.
autocast = functools.partial(torch.amp.autocast, "cuda")


@functools.lru_cache(maxsize=1)
def _identity() -> SE3:
    """Identity SE3 on the GPU, built lazily so that import creates no CUDA context."""
    return SE3.Identity(1, device="cuda")


def _normalize_voxel(image: torch.Tensor) -> torch.Tensor:
    """Standardize each event voxel grid over its non-zero cells (DEVO's `std`).

    All-zero grids pass through unchanged.
    """
    b, n, v, h, w = image.shape
    flat = image.reshape(b, n, -1)
    nonzero = flat != 0.0
    safe_n = nonzero.sum(dim=-1).clamp(min=1)
    mean = flat.sum(dim=-1, dtype=torch.float32) / safe_n
    stddev = torch.sqrt(
        ((flat**2).sum(dim=-1, dtype=torch.float32) / safe_n - mean**2).clamp(min=0.0)
    ).clamp(min=1e-12)
    normed = nonzero.type_as(flat) * (flat - mean[..., None]) / stddev[..., None]
    flat = torch.where((nonzero.sum(dim=-1) > 0)[..., None], normed, flat)
    return flat.reshape(b, n, v, h, w)


class DAPEVOTracker:
    """Single-graph RGB + event tracker."""

    # False in `DPVOTracker`, where the event buffers are None.
    HAS_EVENTS = True

    # Fixed settings, not part of the config.
    MIXED_PRECISION = True
    MOTION_MODEL = "DAMPED_LINEAR"
    MOTION_DAMPING = 0.5

    def __init__(
        self,
        cfg: DAPEVOConfig,
        network,
        ht: int,
        wd: int,
        *,
        buffer_size: int = 1024,
        keyframe_thresh: float | None = None,
        keyframe_thresh_evt_only: float | None = None,
        init_min_event_frac: float = 0.02,
    ) -> None:
        """Allocate the patch graph, the feature buffers and the pyramids.

        `buffer_size` is the number of frames the graph can hold. The keyframe thresholds
        are in feature-map px of this input and default to the config values, unscaled.
        """
        self.cfg = cfg
        self.network = network.cuda().eval()
        self.is_initialized = False
        self.enable_timing = bool(cfg.profile_timing)
        # BA iterations at initialization, per packet and at termination.
        self.init_ba_iters = 12
        self.step_ba_iters = 1
        self.terminate_ba_iters = 12
        self._component_times: dict[str, list[float]] = {}
        self._pending_timings: list[tuple] = []
        torch.set_num_threads(2)

        # Bumped when edges are added or removed; keys the aggregation-layout cache.
        self._graph_version = 0
        self._agg_layout_cache: tuple | None = None

        # The update operator runs in fp16, without autocast.
        self.network.update.half()
        # BA damping, built once to avoid a blocking host-to-device copy per update.
        self._lmbda = torch.full((1,), 1e-4, device="cuda")
        # Compiled copy, used only when a cached layout is supplied (`_run_update_op`).
        self._update_compiled = (
            torch.compile(self.network.update, dynamic=True) if cfg.update_compile else None
        )

        # Compiled with CUDA graphs, lazily on the first call or in `warmup()`.
        self._patchify_compile = bool(cfg.patchify_compile)
        self._patchify_compiled = None

        self.patch_selector = str(cfg.patch_selector).lower()
        # Minimum non-zero voxel fraction to start tracking on a packet without usable RGB
        # (DEVO's 2% test); 0 disables.
        self.init_min_event_frac = float(init_min_event_frac)
        # Empty-event-voxel guard, enforced in `__call__`.
        self.skip_empty_event_voxels = bool(cfg.skip_empty_event_voxels)
        self.min_event_frac = float(cfg.min_event_frac)
        # Set on the first empty event window; until then no event edge mask is built.
        self._empty_evt_seen = False
        # Do not initialize on packets without usable RGB.
        self.init_requires_joint = bool(cfg.init_requires_joint)
        # Eval-time switch that zeroes one modality's correlation and context.
        self.drop_modality = cfg.drop_modality
        if self.drop_modality not in (None, "rgb", "evt"):
            raise ValueError(
                f"drop_modality must be None, 'rgb' or 'evt', got {self.drop_modality!r}"
            )

        self.M = int(cfg.patches_per_frame)
        if self.M <= 0:
            raise ValueError(
                f"tracker needs patches_per_frame > 0 (got {self.M}); "
                "set `patches_per_frame` in the model config."
            )
        self.N = int(buffer_size)

        # Culling thresholds, in feature-map px of this input.
        self.keyframe_thresh = float(
            cfg.keyframe_thresh if keyframe_thresh is None else keyframe_thresh
        )
        evt_only = (
            cfg.keyframe_thresh_evt_only
            if keyframe_thresh_evt_only is None
            else keyframe_thresh_evt_only
        )
        self.keyframe_thresh_evt_only = None if evt_only is None else float(evt_only)

        self.ht = ht
        self.wd = wd

        self.DIM = network.DIM
        self.RES = network.RES
        self.P = network.P

        self.event_voxel_bins = int(cfg.event_voxel_bins)

        self.tlist: list[float] = []
        self.counter = 0

        # Feature-map size; matches the pyramids because patchify crops H, W to multiples of 4.
        self.ht_q = ht_q = ht // self.RES
        self.wd_q = wd_q = wd // self.RES

        if self.MIXED_PRECISION:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.half}
        else:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.float}

        self.pmem = self.mem = 36

        # Per-patch features, one slot per frame (n % pmem): fused context and descriptors.
        self.imap_ = torch.zeros(self.pmem, self.M, self.DIM, **kwargs)
        self.gmap_ = torch.zeros(self.pmem, self.M, 128, self.P, self.P, **kwargs)
        self.gmap_evt_ = (
            torch.zeros(self.pmem, self.M, 128, self.P, self.P, **kwargs)
            if self.HAS_EVENTS
            else None
        )

        self.pg = PatchGraph(self.M, self.N, self.P, self.DIM, self.pmem, **kwargs)

        # Pyramids at stride 1 and 4, one slot per frame (n % mem), channels-last for the kernel.
        self.fmap1_rgb_ = torch.zeros(1, self.mem, ht_q, wd_q, 128, **kwargs)
        self.fmap2_rgb_ = torch.zeros(1, self.mem, ht_q // 4, wd_q // 4, 128, **kwargs)
        if self.HAS_EVENTS:
            self.fmap1_evt_ = torch.zeros(1, self.mem, ht_q, wd_q, 128, **kwargs)
            self.fmap2_evt_ = torch.zeros(1, self.mem, ht_q // 4, wd_q // 4, 128, **kwargs)
        else:
            self.fmap1_evt_ = self.fmap2_evt_ = None

        self.pyramid_rgb = (self.fmap1_rgb_, self.fmap2_rgb_)
        self.pyramid_evt = (self.fmap1_evt_, self.fmap2_evt_) if self.HAS_EVENTS else None

        # Per-frame modality flags: did the packet carry RGB / events?
        self.has_rgb_ = torch.ones(self.N, dtype=torch.bool, device="cuda")
        self.has_evt_ = (
            torch.ones(self.N, dtype=torch.bool, device="cuda") if self.HAS_EVENTS else None
        )
        # Host copies, so culling needs no device read. Write both through `set_frame_modality`.
        self.has_rgb_cpu = np.ones(self.N, dtype=bool)
        self.has_evt_cpu = np.ones(self.N, dtype=bool)
        # Pinned staging for `_motionmag_pair`'s two group keys, so the upload is async.
        self._pair_keys_cpu = torch.empty(2, dtype=torch.long).pin_memory()
        self._pair_keys_gpu = torch.empty(2, dtype=torch.long, device="cuda")

        # Culling counters, reported by `cull_stats`.
        self._kept_rgb = 0
        self._kept_total = 0
        self._n_culled = 0
        self._validate_culling_policy()
        # Set on the first packet without RGB; until then no RGB edge mask is built.
        self._rgb_missing_seen = False

    # --- views

    @property
    def poses(self):
        return self.pg.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.pg.patches_.view(1, self.N * self.M, 3, 3, 3)

    @property
    def intrinsics(self):
        return self.pg.intrinsics_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.pg.index_.view(-1)

    @property
    def imap(self):
        return self.imap_.view(1, self.pmem * self.M, self.DIM)

    @property
    def gmap(self):
        return self.gmap_.view(1, self.pmem * self.M, 128, 3, 3)

    @property
    def gmap_evt(self):
        """Per-patch event matching descriptors, the event counterpart of `gmap`."""
        return self.gmap_evt_.view(1, self.pmem * self.M, 128, self.P, self.P)

    @property
    def retained_rgb_fraction(self) -> float:
        """Fraction of the frames currently in the graph that carried RGB."""
        return (self._kept_rgb / self._kept_total) if self._kept_total else 1.0

    @property
    def cull_stats(self) -> dict:
        """How many frames culling removed, and how many RGB frames the graph kept."""
        return {
            "retained_rgb_fraction": self.retained_rgb_fraction,
            "kept_rgb": self._kept_rgb,
            "kept_total": self._kept_total,
            "n_culled": self._n_culled,
        }

    @property
    def n(self):
        return self.pg.n

    @n.setter
    def n(self, val):
        self.pg.n = val

    @property
    def m(self):
        return self.pg.m

    @m.setter
    def m(self, val):
        self.pg.m = val

    # --- trajectory

    def get_pose(self, t):
        """World-to-camera SE3 of packet `t`, following `pg.delta` for culled frames."""
        cache = self._pose_cache
        chain = []
        while t not in self.traj and t not in cache:
            t0, dP = self.pg.delta[t]
            chain.append((t, dP))
            t = t0
        pose = cache[t] if t in cache else SE3(self.traj[t])
        for ti, dP in reversed(chain):
            pose = dP * pose
            cache[ti] = pose
        return pose

    def terminate(self):
        """Run the final BA iterations and return `(poses, tstamps)` for every packet.

        `poses` is a camera-to-world `(counter, 7)` numpy array, culled frames included.
        """
        for _ in range(self.terminate_ba_iters):
            self.update()

        self.traj = {}
        for i in range(self.n):
            self.traj[self.pg.tstamps_[i]] = self.pg.poses_[i]

        self._pose_cache = {}
        poses = [self.get_pose(t) for t in range(self.counter)]
        poses = lietorch.stack(poses, dim=0)
        poses = poses.inv().data.cpu().numpy()
        tstamps = np.array(self.tlist, dtype=np.float64)
        return poses, tstamps

    # --- correlation

    def set_frame_modality(self, where, *, has_rgb=None, has_evt=None) -> None:
        """Set the modality flags of frame(s) `where` (index or slice) on device and host.

        Always write the flags through here, so the two copies stay in sync.
        """

        def _host(v):
            # Tensors are accepted for the tests; the tracker passes bools.
            return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v

        if has_rgb is not None:
            self.has_rgb_[where] = has_rgb
            self.has_rgb_cpu[where] = _host(has_rgb)
        if has_evt is not None and self.has_evt_ is not None:
            self.has_evt_[where] = has_evt
            self.has_evt_cpu[where] = _host(has_evt)

    def _modality_edge_mask(self, kk: torch.Tensor, jj: torch.Tensor):
        """Per-edge bool "both endpoints carried RGB", or None if every frame so far did.

        Do not cache the result: `keyframe()` renumbers the edges.
        """
        if not self._rgb_missing_seen or kk.numel() == 0:
            return None
        return self.has_rgb_[self.ix[kk].long()] & self.has_rgb_[jj.long()]

    def _modality_edge_mask_evt(self, kk: torch.Tensor, jj: torch.Tensor):
        """Per-edge bool "both endpoints carried events", or None if no window was empty."""
        if not self._empty_evt_seen or kk.numel() == 0:
            return None
        return self.has_evt_[self.ix[kk].long()] & self.has_evt_[jj.long()]

    def corr(self, coords, indicies=None, skip_rgb: bool = False):
        """Correlate every edge against both pyramids; returns `(1, E, 2 * 882)`, RGB first.

        `skip_rgb=True` returns zeros for the RGB half without launching its kernel.
        """
        # `indicies` is (kk, jj): kk % (M * pmem) is the patch's gmap slot, jj % mem the
        # target frame's pyramid slot.
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii_local = ii % (self.M * self.pmem)
        jj_local = jj % self.mem

        def _corr_all(pyramid, idx_i, idx_j, c_in, gmap=None):
            # Both pyramid levels in one launch; returns (1, E, 882).
            gmap = self.gmap if gmap is None else gmap
            return altcorr.corr_fused(gmap, pyramid[0], pyramid[1], c_in, idx_i, idx_j, 3)

        c_in = coords.contiguous()
        c_evt = _corr_all(self.pyramid_evt, ii_local, jj_local, c_in, self.gmap_evt)
        # With no RGB edge every gate is clamped to events, so the RGB half is unused.
        if skip_rgb:
            c_rgb = torch.zeros_like(c_evt)
        else:
            c_rgb = _corr_all(self.pyramid_rgb, ii_local, jj_local, c_in, self.gmap)
        if self.drop_modality == "rgb":
            c_rgb = torch.zeros_like(c_rgb)
        elif self.drop_modality == "evt":
            c_evt = torch.zeros_like(c_evt)
        return torch.cat([c_rgb, c_evt], dim=-1)

    def _stash_pyramid(self, fmap, buf1, buf2):
        """Write a `(1, 1, C, H, W)` feature map into pyramid slot `n % mem`, channels-last."""
        slot = self.n % self.mem
        buf1[:, slot] = fmap[0].permute(0, 2, 3, 1)
        buf2[:, slot] = F.avg_pool2d(fmap[0], 4, 4).permute(0, 2, 3, 1)

    def reproject(self, indicies=None):
        """Reproject each edge's patch into its target frame; returns `(1, E, 2, P, P)`."""
        ii, jj, kk = indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        coords = pops.transform(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk)
        return coords.permute(0, 1, 4, 2, 3).contiguous()

    # --- factors

    def append_factors(self, ii, jj):
        """Append edges from patches `ii` (global indices, stored as `kk`) to frames `jj`."""
        self.pg.jj = torch.cat([self.pg.jj, jj])
        self.pg.kk = torch.cat([self.pg.kk, ii])
        self.pg.ii = torch.cat([self.pg.ii, self.ix[ii]])

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        self.pg.net = torch.cat([self.pg.net, net], dim=1)
        self._graph_version += 1

    def _drop_no_modality_edges(self, kk: torch.Tensor, jj: torch.Tensor):
        """Drop edges whose endpoints share no modality (an RGB-only and an event-only frame).

        `clamp_gate` cannot express "neither". No-op until an event window has been empty.
        """
        if self.has_evt_ is None or not self._empty_evt_seen or kk.numel() == 0:
            return kk, jj
        src, tgt = self.ix[kk].long(), jj.long()
        ok = (self.has_rgb_[src] & self.has_rgb_[tgt]) | (self.has_evt_[src] & self.has_evt_[tgt])
        if bool(ok.all()):
            return kk, jj
        return kk[ok], jj[ok]

    def remove_factors(self, m):
        """Remove the edges where the bool mask `m` is True."""
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        keep = (~m).nonzero(as_tuple=True)[0]
        self.pg.weight = self.pg.weight[:, keep]
        self.pg.target = self.pg.target[:, keep]
        self.pg.ii = self.pg.ii[keep]
        self.pg.jj = self.pg.jj[keep]
        self.pg.kk = self.pg.kk[keep]
        self.pg.net = self.pg.net[:, keep]
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        self._graph_version += 1

    # --- keyframing

    def _voxel_is_empty(self, voxel: "torch.Tensor | None") -> bool:
        """True if `voxel` is None, all zero, or below `min_event_frac` non-zero cells."""
        if voxel is None:
            return True
        if self.min_event_frac <= 0.0:
            return not bool(voxel.any().item())
        return int(torch.count_nonzero(voxel).item()) < self.min_event_frac * voxel.numel()

    def _rgb_usable(self, has_rgb: bool) -> bool:
        """True if this packet's RGB is present and not dropped by `drop_modality`."""
        return bool(has_rgb) and self.drop_modality != "rgb"

    def motion_probe(self):
        """Median flow correction (px) of the previous frame's patches in the new frame.

        One update pass on those M edges, without adding them to the graph. Used before
        initialization to reject frames with too little motion.
        """
        base = self.m - self.M  # first global patch index of the previous frame
        kk = torch.arange(base, base + self.M, device="cuda")
        jj = self.n * torch.ones_like(kk)
        ii = self.ix[kk]

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        coords = self.reproject(indicies=(ii, jj, kk))

        rgb_valid = self._modality_edge_mask(kk, jj)
        evt_valid = self._modality_edge_mask_evt(kk, jj)
        skip_rgb = rgb_valid is not None and not bool(rgb_valid.any())
        with autocast(enabled=self.MIXED_PRECISION):
            corr = self.corr(coords, indicies=(kk, jj), skip_rgb=skip_rgb)
        ctx = self.imap[:, kk % (self.M * self.pmem)]
        net, (delta, weight, _) = self._run_update_op(
            net,
            ctx,
            corr,
            ii,
            jj,
            kk,
            layout=None,
            rgb_valid=rgb_valid,
            evt_valid=evt_valid,
        )

        return torch.quantile(delta.norm(dim=-1).float(), 0.5)

    def _motionmag_pair(self, i, j, layout=None):
        """Mean flow magnitude of the i -> j edges plus that of the j -> i edges.

        With `layout` the edges come from the cached `AggLayout.ij` grouping, otherwise from
        a bool mask. Returns +inf if either direction has no edges.
        """
        if layout is not None:
            # Upload the two group keys through the pinned buffer, so the copy does not block.
            self._pair_keys_cpu[0] = i * 12345 + j
            self._pair_keys_cpu[1] = j * 12345 + i
            keys = self._pair_keys_gpu
            keys.copy_(self._pair_keys_cpu, non_blocking=True)
            rows, valid = layout.ij.rows_for_keys(keys)  # (2, Gmax) each
            edges = rows.reshape(-1)
            ii, jj, kk = self.pg.ii[edges], self.pg.jj[edges], self.pg.kk[edges]
            flow, _ = pops.flow_mag(
                SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk, beta=0.5
            )
            # (2, Gmax): per-edge mean over the P*P patch pixels.
            flow = flow.view(2, rows.shape[1], -1).float().mean(dim=-1)
            w = valid.float()
            stats = torch.stack(
                [
                    (flow[0] * w[0]).sum(),
                    w[0].sum(),
                    (flow[1] * w[1]).sum(),
                    w[1].sum(),
                ]
            ).tolist()
        else:
            k_fwd = (self.pg.ii == i) & (self.pg.jj == j)
            k_bwd = (self.pg.ii == j) & (self.pg.jj == i)
            idx = (k_fwd | k_bwd).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                return float("inf")
            ii = self.pg.ii[idx]
            jj = self.pg.jj[idx]
            kk = self.pg.kk[idx]
            flow, _ = pops.flow_mag(
                SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk, beta=0.5
            )
            fwd = (ii == i).view(-1)
            # Per-edge mean over the P*P patch pixels.
            flow = flow.view(1, fwd.numel(), -1).float().mean(dim=-1).view(-1)
            # One transfer for both directional sums and counts.
            stats = torch.stack(
                [
                    (flow * fwd).sum(),
                    fwd.sum().float(),
                    (flow * ~fwd).sum(),
                    (~fwd).sum().float(),
                ]
            ).tolist()

        fwd_sum, fwd_n, bwd_sum, bwd_n = stats
        if fwd_n == 0 or bwd_n == 0:
            return float("inf")
        return fwd_sum / fwd_n + bwd_sum / bwd_n

    def _cull_threshold(self, k: int) -> float:
        """Culling threshold for candidate frame `k`, in feature-map px.

        RGB-less candidates use `keyframe_thresh_evt_only` when it is set.
        """
        base = self.keyframe_thresh
        alt = self.keyframe_thresh_evt_only
        if alt is None or not (0 <= k < self.n):
            return base
        # Host copy: no device read.
        return alt if not bool(self.has_rgb_cpu[k]) else base

    def _validate_culling_policy(self) -> None:
        """Raise ValueError on culling settings that cannot work.

        `keyframe_index` must be below `optimization_window`, and 'subgraph' culling needs
        `keyframe_thresh <= keyframe_thresh_evt_only`.
        """
        k_idx = int(self.cfg.keyframe_index)
        window = int(self.cfg.optimization_window)
        if k_idx >= window:
            raise ValueError(
                f"keyframe_index ({k_idx}) must be below optimization_window ({window})."
            )
        if str(self.cfg.keyframe_culling) != "subgraph":
            return
        alt = self.keyframe_thresh_evt_only
        if alt is not None and float(alt) < float(self.keyframe_thresh):
            raise ValueError(
                "keyframe_culling='subgraph' requires keyframe_thresh <= "
                f"keyframe_thresh_evt_only, got {self.keyframe_thresh} > {alt}."
            )

    def _cull_neighbors(self, cand: int):
        """Frame pair to measure `cand`'s motion against, within its own modality.

        A candidate with RGB uses the nearest RGB frame on each side. One without uses its
        immediate neighbors, or the nearest event frames once an event window has been
        empty. Returns None if one side has no such frame; `keyframe()` then keeps `cand`.
        """
        lo, hi = cand - 1, cand + 1
        if not (0 <= cand < self.n):
            return lo, hi
        # Search within patch_lifetime: frames further apart share no edges.
        r = int(self.cfg.patch_lifetime)
        a, b = max(0, cand - r), min(self.n, cand + r + 1)
        flags = self.has_rgb_cpu[a:b]
        if not flags[cand - a]:
            # RGB-less candidate: every frame has events unless a window was empty.
            if not self._empty_evt_seen or self.has_evt_ is None:
                return lo, hi
            eflags = self.has_evt_cpu[a:b]
            if not eflags[cand - a]:
                return lo, hi  # carries neither; such packets are never accepted
            prev_evt = next((k for k in range(cand - 1, a - 1, -1) if eflags[k - a]), None)
            next_evt = next((k for k in range(cand + 1, b) if eflags[k - a]), None)
            if prev_evt is None or next_evt is None:
                return None
            return prev_evt, next_evt
        prev_rgb = next((k for k in range(cand - 1, a - 1, -1) if flags[k - a]), None)
        next_rgb = next((k for k in range(cand + 1, b) if flags[k - a]), None)
        if prev_rgb is None or next_rgb is None:
            return None
        return prev_rgb, next_rgb

    def keyframe(self):
        """DPVO-style keyframe culling, then removal of old edges.

        The candidate is frame `n - keyframe_index`. It is removed if half its two-way flow
        over the measured pair is below the threshold; its relative pose is kept in
        `pg.delta` and the buffers are compacted.
        """
        policy = str(self.cfg.keyframe_culling)
        cand = self.n - self.cfg.keyframe_index
        # 'original' uses the immediate neighbors, 'subgraph' the candidate's own modality.
        pair = self._cull_neighbors(cand) if policy == "subgraph" else (cand - 1, cand + 1)
        # Reuse the layout `update()` built, if the edges have not changed since.
        cache = self._agg_layout_cache
        layout = cache[1] if cache is not None and cache[0] == self._graph_version else None
        # No pair: keep the candidate.
        m = self._motionmag_pair(*pair, layout=layout) if pair is not None else float("inf")
        thresh = self._cull_threshold(cand)
        culled = m / 2 < thresh
        cand_rgb = bool(self.has_rgb_cpu[cand]) if 0 <= cand < self.n else True
        self._kept_rgb -= int(culled and cand_rgb)
        self._kept_total -= int(culled)
        self._n_culled += int(culled)

        if culled:
            k = cand
            t0 = self.pg.tstamps_[k - 1]
            t1 = self.pg.tstamps_[k]

            dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k - 1]).inv()
            self.pg.delta[t1] = (t0, dP)

            to_remove = (self.pg.ii == k) | (self.pg.jj == k)
            self.remove_factors(to_remove)

            # Renumber everything past frame k (kk shifts by M). Arithmetic on the mask avoids
            # the host syncs of a masked in-place update.
            after_i = (self.pg.ii > k).long()
            self.pg.kk -= after_i * self.M
            self.pg.ii -= after_i
            self.pg.jj -= (self.pg.jj > k).long()

            # Slide the per-frame buffers down by one over [k, n-1); circular ones by wrapped index.
            if k < self.n - 1:
                sl_dst = slice(k, self.n - 1)
                sl_src = slice(k + 1, self.n)
                self.pg.tstamps_[sl_dst] = self.pg.tstamps_[sl_src].copy()  # numpy
                self.pg.poses_[sl_dst] = self.pg.poses_[sl_src].clone()
                self.pg.patches_[sl_dst] = self.pg.patches_[sl_src].clone()
                self.pg.intrinsics_[sl_dst] = self.pg.intrinsics_[sl_src].clone()
                self.has_rgb_[sl_dst] = self.has_rgb_[sl_src].clone()
                self.has_rgb_cpu[sl_dst] = self.has_rgb_cpu[sl_src].copy()
                if self.has_evt_ is not None:
                    self.has_evt_[sl_dst] = self.has_evt_[sl_src].clone()
                    self.has_evt_cpu[sl_dst] = self.has_evt_cpu[sl_src].copy()

                idx = torch.arange(k, self.n - 1, device="cuda")
                dst_p, src_p = idx % self.pmem, (idx + 1) % self.pmem
                self.imap_[dst_p] = self.imap_[src_p]
                self.gmap_[dst_p] = self.gmap_[src_p]
                if self.gmap_evt_ is not None:
                    self.gmap_evt_[dst_p] = self.gmap_evt_[src_p]
                dst_m, src_m = idx % self.mem, (idx + 1) % self.mem
                self.fmap1_rgb_[0, dst_m] = self.fmap1_rgb_[0, src_m]
                self.fmap2_rgb_[0, dst_m] = self.fmap2_rgb_[0, src_m]
                # None when HAS_EVENTS is False.
                if self.fmap1_evt_ is not None:
                    self.fmap1_evt_[0, dst_m] = self.fmap1_evt_[0, src_m]
                    self.fmap2_evt_[0, dst_m] = self.fmap2_evt_[0, src_m]

            self.n -= 1
            self.m -= self.M

        to_remove = self.ix[self.pg.kk] < self.n - self.cfg.removal_window
        self.remove_factors(to_remove)

    # --- BA

    def _agg_layout(self):
        """Dense aggregation layout for the current edges, cached per `_graph_version`."""
        cache = self._agg_layout_cache
        if cache is None or cache[0] != self._graph_version:
            layout = AggLayout.build(self.pg.ii, self.pg.jj, self.pg.kk)
            self._agg_layout_cache = (self._graph_version, layout)
            return layout
        return cache[1]

    def _run_update_op(self, net, ctx, corr, ii, jj, kk, layout, rgb_valid=None, evt_valid=None):
        """Run the update operator in fp16; returns `(net, (delta, weight, gate))`.

        The compiled operator needs a cached `layout`; without one the eager operator runs.
        """
        run = (
            self._update_compiled
            if (self._update_compiled is not None and layout is not None)
            else self.network.update
        )
        return run(
            net.half(),
            ctx.half(),
            corr.half(),
            ii,
            jj,
            kk,
            layout=layout,
            rgb_valid=rgb_valid,
            evt_valid=evt_valid,
        )

    def update(self):
        """One iteration: reproject, correlate, run the update operator, then windowed BA."""
        t0, t1 = self._t_start()
        coords = self.reproject()
        center = coords[..., self.P // 2, self.P // 2]
        self._t_end("reproject_ms", t0, t1)

        # --- correlation
        # The masks are rebuilt every iteration: `keyframe()` renumbers the edges.
        rgb_valid = self._modality_edge_mask(self.pg.kk, self.pg.jj)
        evt_valid = self._modality_edge_mask_evt(self.pg.kk, self.pg.jj)
        skip_rgb = rgb_valid is not None and not bool(rgb_valid.any())
        t0, t1 = self._t_start()
        with autocast(enabled=True):
            corr = self.corr(coords, skip_rgb=skip_rgb)
        self._t_end("corr_ms", t0, t1)

        # --- update operator
        t0, t1 = self._t_start()
        layout = self._agg_layout()
        self._t_end("layout_ms", t0, t1)
        t0, t1 = self._t_start()
        ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]
        self.pg.net, (delta, weight, gate) = self._run_update_op(
            self.pg.net,
            ctx,
            corr,
            self.pg.ii,
            self.pg.jj,
            self.pg.kk,
            layout,
            rgb_valid=rgb_valid,
            evt_valid=evt_valid,
        )
        self._t_end("update_op_ms", t0, t1)

        weight = weight.float()
        target = center + delta.float()

        self.pg.target = target
        self.pg.weight = weight

        # --- BA over the local window; poses before `_t0` are held fixed.
        t0, t1 = self._t_start()
        try:
            _t0 = self.n - self.cfg.optimization_window if self.is_initialized else 1
            _t0 = max(_t0, 1)
            fastba.BA(
                self.poses,
                self.patches,
                self.intrinsics,
                target,
                weight,
                self._lmbda,
                self.pg.ii,
                self.pg.jj,
                self.pg.kk,
                _t0,
                self.n,
                iterations=2,
            )
        except Exception:
            print("Warning BA failed...")
        self._t_end("ba_ms", t0, t1)

    # --- edges

    def __edges_forw(self):
        """(kk, jj) from patches of frames [n - patch_lifetime, n - 1) into frame n - 1."""
        r = self.cfg.patch_lifetime
        t0 = self.M * max((self.n - r), 0)
        t1 = self.M * max((self.n - 1), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(self.n - 1, self.n, device="cuda"),
            indexing="ij",
        )

    def __edges_back(self):
        """(kk, jj) from frame n - 1's patches into frames [n - patch_lifetime, n)."""
        r = self.cfg.patch_lifetime
        t0 = self.M * max((self.n - 1), 0)
        t1 = self.M * max((self.n - 0), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(max(self.n - r, 0), self.n, device="cuda"),
            indexing="ij",
        )

    # --- patchify

    @staticmethod
    def _crop_to_multiple_of_4(x: torch.Tensor) -> torch.Tensor:
        """Crop the last two dims of `x` to multiples of 4 and return it contiguous.

        Contiguous, because strides are a torch.compile guard: one layout, one graph.
        """
        h, w = x.shape[-2:]
        h_c = h - (h % 4)
        w_c = w - (w % 4)
        if (h_c, w_c) != (h, w):
            x = x[..., :h_c, :w_c]
        return x.contiguous()

    def _patchify(
        self, rgb_image: "torch.Tensor | None", voxel: torch.Tensor, has_evt: bool = True
    ):
        """Patchify both modalities at one set of centroids via `network.patchify`.

        Returns `(fmap_rgb, fmap_evt, gmap_rgb, gmap_evt, imap, patches)`. With
        `rgb_image=None` the RGB encoder is skipped and `fmap_rgb` is None;
        `has_evt=False` marks an empty event window.
        """
        img = rgb_image
        if img is not None:
            if img.dim() == 3:
                img = img.unsqueeze(0).unsqueeze(0)  # (1,1,3,H,W)
            elif img.dim() == 4:
                img = img.unsqueeze(0)
            img = self._crop_to_multiple_of_4(img)

        v = voxel
        if v.dim() == 3:
            v = v.unsqueeze(0).unsqueeze(0)  # (1,1,V,H,W)
        elif v.dim() == 4:
            v = v.unsqueeze(0)
        v = self._crop_to_multiple_of_4(v)

        # An empty event window is passed as a mask; the event encoder still runs on zeros.
        evt_mask = None if has_evt else torch.zeros((1, 1), dtype=torch.bool, device=v.device)

        # Only `_patchify_core` is compiled; the view ops above stay outside.
        core = self._patchify_core
        if self._patchify_compile:
            if self._patchify_compiled is None:
                self._patchify_compiled = torch.compile(self._patchify_core, mode="reduce-overhead")
            core = self._patchify_compiled
        return core(img, v, evt_mask)

    def _patchify_core(
        self, img: "torch.Tensor | None", v: torch.Tensor, evt_mask: "torch.Tensor | None"
    ):
        """The compiled part of `_patchify`: normalize both inputs, run `network.patchify`."""
        if img is not None:
            img = 2 * (img.float() / 255.0) - 0.5
        v = _normalize_voxel(v.float())
        with autocast(enabled=self.MIXED_PRECISION):
            return self.network.patchify(
                img,
                v,
                self.M,
                selector=self.patch_selector,
                drop_modality=self.drop_modality,
                has_evt=evt_mask,
            )

    def _warmup_edge_sets(self):
        """Random (ii, jj, kk) edge sets at two sizes, so dynamic=True generalizes."""
        for e in (4096, 8192):
            yield (
                torch.randint(0, self.mem, (e,), device="cuda"),
                torch.randint(0, self.mem, (e,), device="cuda"),
                torch.randint(0, self.M * self.pmem, (e,), device="cuda"),
            )

    @torch.no_grad()
    def warmup(self) -> float:
        """Run all torch.compile work on dummy inputs before tracking; returns the seconds.

        Tracker state is untouched and the RNG states are restored.
        """
        if not (self._patchify_compile or self._update_compiled is not None):
            return 0.0

        # torch.compile caches per process: only the first tracker of a kind and size compiles.
        key = (type(self).__name__, self.ht, self.wd)
        print(
            "[model] reusing the compiled model"
            if key in _WARMED
            else "[model] compiling the model (torch.compile) ...",
            flush=True,
        )
        t0 = time.perf_counter()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        try:
            if self._patchify_compile:
                # The dummies must match a real packet in dtype, rank and layout, or the first
                # real packet recompiles.
                vox = torch.rand(self.event_voxel_bins, self.ht, self.wd, device="cuda")
                img = torch.randint(0, 255, (3, self.ht, self.wd), dtype=torch.uint8, device="cuda")
                # Three calls: CUDA graphs are recorded only after a few eager runs.
                for _ in range(3):
                    self._patchify(img, vox)
                # RGB-less packets compile to their own graph.
                if self.HAS_EVENTS:
                    for _ in range(3):
                        self._patchify(None, vox)

            if self._update_compiled is not None:
                dim = self.network.update.dim
                # Read from the operator: the RGB-only operator takes one volume, not two.
                width = self.network.update.corr_in_width
                for ii, jj, kk in self._warmup_edge_sets():
                    e = ii.numel()
                    layout = AggLayout.build(ii, jj, kk)
                    args = (
                        torch.zeros(1, e, dim, device="cuda", dtype=torch.half),
                        torch.zeros(1, e, dim, device="cuda", dtype=torch.half),
                        torch.zeros(1, e, width, device="cuda", dtype=torch.half),
                        ii,
                        jj,
                        kk,
                        layout,
                    )
                    # Both masks None: the common case.
                    self._run_update_op(*args)
                    # Then the other None / tensor combinations. The two masks must be distinct
                    # tensors, or dynamo guards on the aliasing and recompiles later.
                    if self.HAS_EVENTS:
                        m_rgb = torch.ones(e, dtype=torch.bool, device="cuda")
                        m_evt = torch.ones(e, dtype=torch.bool, device="cuda")
                        for r in (None, m_rgb):
                            for v in (None, m_evt):
                                if r is None and v is None:
                                    continue  # already warmed above
                                self._run_update_op(*args, rgb_valid=r, evt_valid=v)
            torch.cuda.synchronize()
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
        _WARMED.add(key)
        return time.perf_counter() - t0

    def _t_start(self):
        """Return a started CUDA event pair, or (None, None) if timing is disabled."""
        if not self.enable_timing:
            return None, None
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        return t0, t1

    def _t_end(self, name: str, t0, t1) -> None:
        """Record the end event and queue the pair; resolved later without a sync here."""
        if t0 is None:
            return
        t1.record()
        self._pending_timings.append((name, t0, t1))
        # Bound the queue: drain the pairs that already completed.
        if len(self._pending_timings) > 256:
            self._resolve_pending_timings(force=False)

    def _resolve_pending_timings(self, force: bool = True) -> None:
        """Move queued event pairs into `_component_times`.

        `force=True` synchronizes and drains everything; otherwise only completed pairs.
        """
        if not self._pending_timings:
            return
        if force:
            torch.cuda.synchronize()
        remaining = []
        for name, t0, t1 in self._pending_timings:
            if force or t1.query():
                self._component_times.setdefault(name, []).append(t0.elapsed_time(t1))
            else:
                remaining.append((name, t0, t1))
        self._pending_timings = remaining

    def component_timing_stats(self) -> dict:
        """Per-component CUDA timing stats (ms). Empty when enable_timing=False."""
        self._resolve_pending_timings()
        stats: dict = {}
        for name, times in self._component_times.items():
            if not times:
                continue
            arr = np.array(times, dtype=np.float64)
            stats[name] = {
                "mean_ms": float(arr.mean()),
                "median_ms": float(np.median(arr)),
                "min_ms": float(arr.min()),
                "max_ms": float(arr.max()),
                "total_ms": float(arr.sum()),
                "n": len(times),
            }
        return stats

    # --- main loop

    def __call__(
        self,
        tstamp: float,
        rgb_image: torch.Tensor | None,
        voxel: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> None:
        """Ingest one packet: RGB frame `(3, H, W)` uint8 or None, event voxel `(V, H, W)`.

        `intrinsics` are (fx, fy, cx, cy) in image pixels.
        """
        if (self.n + 1) >= self.N:
            raise RuntimeError(f"PatchGraph buffer full ({self.N} frames). Increase buffer_size.")

        has_rgb = rgb_image is not None
        # Do not start on an event-only packet with almost no events (as in DEVO).
        if self.n == 0 and self.init_min_event_frac > 0.0 and not self._rgb_usable(has_rgb):
            nonzero = int(torch.count_nonzero(voxel).item())
            if nonzero < self.init_min_event_frac * voxel.numel():
                return

        # An event-only packet with an empty voxel is skipped and gets an identity relative
        # pose. With RGB it is still tracked, and `has_evt` clamps the gate.
        has_evt = not self._voxel_is_empty(voxel) if self.skip_empty_event_voxels else True
        if not has_evt and not self._rgb_usable(has_rgb):
            self.tlist.append(float(tstamp))
            self.counter += 1
            self.pg.delta[self.counter - 1] = (self.counter - 2, _identity()[0])
            return
        if not has_evt:
            self._empty_evt_seen = True

        # `init_requires_joint`: before initialization, skip packets without usable RGB
        # (unless `drop_modality: rgb` makes every packet one).
        if (
            self.init_requires_joint
            and not self.is_initialized
            and self._rgb_usable(True)
            and not self._rgb_usable(has_rgb)
        ):
            return

        self.set_frame_modality(self.n, has_rgb=has_rgb, has_evt=has_evt)
        if not has_rgb:
            self._rgb_missing_seen = True

        # `gmap2` holds the event descriptors.
        t0_all, t1_all = self._t_start()
        fmap_rgb, fmap_evt, gmap, gmap2, imap, patches = self._patchify(
            rgb_image if has_rgb else None,
            voxel,
            has_evt=has_evt,
        )
        self._t_end("patchify_ms", t0_all, t1_all)

        # Frame state.
        self.tlist.append(float(tstamp))
        self.pg.tstamps_[self.n] = self.counter
        self.pg.intrinsics_[self.n] = intrinsics.to(self.pg.intrinsics_.device) / self.RES

        self.pg.index_[self.n + 1] = self.n + 1

        # Motion model: damped constant velocity, scaled by the timestamp ratio.
        if self.n > 1:
            if self.MOTION_MODEL == "DAMPED_LINEAR":
                P1 = SE3(self.pg.poses_[self.n - 1])
                P2 = SE3(self.pg.poses_[self.n - 2])
                _vals = [1] * 3 + self.tlist
                a, b, c = _vals[-3], _vals[-2], _vals[-1]
                fac = (c - b) / (b - a) if (b - a) != 0 else 1.0
                xi = self.MOTION_DAMPING * fac * (P1 * P2.inv()).log()
                tvec_qvec = (SE3.exp(xi) * P1).data
                self.pg.poses_[self.n] = tvec_qvec
            else:
                self.pg.poses_[self.n] = self.pg.poses_[self.n - 1]

        # Random inverse depths; once initialized, the median of the last 3 frames.
        patches[:, :, 2] = torch.rand_like(patches[:, :, 2, 0, 0, None, None])
        if self.is_initialized:
            s = torch.median(self.pg.patches_[self.n - 3 : self.n, :, 2])
            patches[:, :, 2] = s

        self.pg.patches_[self.n] = patches

        # Stash features in circular slots n % pmem (per-patch) and n % mem (pyramids).
        t0_stash, t1_stash = self._t_start()
        self.imap_[self.n % self.pmem] = imap.squeeze()
        self.gmap_[self.n % self.pmem] = gmap.squeeze(0)
        if gmap2 is not None:
            self.gmap_evt_[self.n % self.pmem] = gmap2.squeeze(0)
        # Without RGB the slot keeps a stale frame; nothing reads it (see `corr`).
        if fmap_rgb is not None:
            self._stash_pyramid(fmap_rgb, self.fmap1_rgb_, self.fmap2_rgb_)
        # None when HAS_EVENTS is False.
        if fmap_evt is not None:
            self._stash_pyramid(fmap_evt, self.fmap1_evt_, self.fmap2_evt_)
        self._t_end("stash_ms", t0_stash, t1_stash)

        self.counter += 1

        # Before initialization, drop frames with too little motion (median flow < 2 px).
        # The packet stays in the output with an identity pose relative to the previous one.
        if self.n > 0 and not self.is_initialized:
            if self.motion_probe() < 2.0:
                self.pg.delta[self.counter - 1] = (self.counter - 2, _identity()[0])
                return

        self.n += 1
        self.m += self.M
        self._kept_total += 1
        self._kept_rgb += int(has_rgb)

        # Forward and backward edges, minus any with no modality shared by both ends.
        t0, t1 = self._t_start()
        self.append_factors(*self._drop_no_modality_edges(*self.__edges_forw()))
        self.append_factors(*self._drop_no_modality_edges(*self.__edges_back()))
        self._t_end("edges_ms", t0, t1)

        # Initialize at 8 accepted frames; afterwards `step_ba_iters` updates and one
        # culling step per packet.
        if self.n == 8 and not self.is_initialized:
            self.is_initialized = True
            for _ in range(self.init_ba_iters):
                self.update()
        elif self.is_initialized:
            for _ in range(self.step_ba_iters):
                self.update()
            t0, t1 = self._t_start()
            self.keyframe()
            self._t_end("keyframe_ms", t0, t1)


class DPVOTracker(DAPEVOTracker):
    """RGB-only tracker (`arch: dpvo`), pairing with `vonet.DPVONet`."""

    HAS_EVENTS = False

    def __init__(self, cfg: DAPEVOConfig, network, ht: int, wd: int, **kwargs) -> None:
        """As the base, but `patch_selector` must be 'random' and `drop_modality` None."""
        # These settings only exist on the fused model.
        if str(cfg.patch_selector).lower() != "random":
            raise ValueError(
                "arch='dpvo' has no event patchifier, so patch_selector must be "
                f"'random' (got {cfg.patch_selector!r})."
            )
        if cfg.drop_modality is not None:
            raise ValueError(
                "arch='dpvo' has one modality, so there is nothing to drop (got "
                f"drop_modality={cfg.drop_modality!r}). drop_modality needs arch='dapevo'."
            )

        # There is no event window to test, so the event guards are switched off.
        super().__init__(cfg, network, ht, wd, **kwargs)
        self.skip_empty_event_voxels = False
        self.min_event_frac = 0.0
        self.init_min_event_frac = 0.0

    # --- correlation

    def corr(self, coords, indicies=None, skip_rgb: bool = False):
        """Correlate every edge against the RGB pyramid; returns `(1, E, 882)`.

        `skip_rgb` is ignored.
        """
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        # `ii` is the global patch index kk. One launch for both pyramid levels.
        return altcorr.corr_fused(
            self.gmap,
            self.fmap1_rgb_,
            self.fmap2_rgb_,
            coords.contiguous(),
            ii % (self.M * self.pmem),
            jj % self.mem,
            3,
        )

    # --- patchify

    def _patchify(self, rgb_image: "torch.Tensor | None", voxel=None, has_evt: bool = True):
        """RGB-only patchify; `voxel` and `has_evt` are unused. Raises if RGB is missing."""
        img = rgb_image
        if img is None:
            raise ValueError(
                "arch='dpvo' needs an RGB frame in every packet, but this one has none. "
                "Only arch='dapevo' can track on events alone."
            )
        if img.dim() == 3:
            img = img.unsqueeze(0).unsqueeze(0)  # (1,1,3,H,W)
        elif img.dim() == 4:
            img = img.unsqueeze(0)
        img = self._crop_to_multiple_of_4(img)

        # As in the base, the view ops stay outside the compiled region.
        core = self._patchify_core
        if self._patchify_compile:
            if self._patchify_compiled is None:
                self._patchify_compiled = torch.compile(self._patchify_core, mode="reduce-overhead")
            core = self._patchify_compiled
        return core(img)

    def _patchify_core(self, img: torch.Tensor):
        """The compiled part: normalize, then run the RGB patchifier."""
        img = 2 * (img.float() / 255.0) - 0.5
        with autocast(enabled=self.MIXED_PRECISION):
            return self.network.patchify(img, self.M)
