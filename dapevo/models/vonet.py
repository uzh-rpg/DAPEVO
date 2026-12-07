"""The DAPEVO network: an RGB and an event patchifier and one fused update operator.

`forward()` is the unrolled training path; at inference the tracker calls `patchify()`
and `update` directly. `DPVONet` at the end is the RGB-only baseline (`arch: dpvo`).
"""

from __future__ import annotations

import functools

import numpy as np
import torch
import torch.nn as nn

from dapevo.models import projective_ops as pops
from dapevo.models.differentiable_ba import BA
from dapevo.models.fusion import ContextFusion
from dapevo.models.geom import coords_grid_with_index, flatmeshgrid, set_depth
from dapevo.models.patch_selector import PatchSelector, SelectionMethod
from dapevo.models.patchifier import PatchifierEvent, PatchifierRGB
from dapevo.models.update import DIM, CorrBlock, Update
from dapevo.ops import altcorr
from dapevo.ops.lietorch import SE3
from dapevo.stream.voxelization import evs2rgb, rgb2evs
from dapevo.stream.voxelization import std as voxel_std


def _rescale(voxs: torch.Tensor, sequence: bool = True) -> torch.Tensor:
    """DEVO's rescale(), using torch.tensor() so it accepts GPU tensors."""
    b, n, c, h, w = voxs.shape
    flatten_voxs = voxs.reshape(b, -1) if sequence else voxs.reshape(b, n, -1)
    pos = flatten_voxs > 0.0
    neg = flatten_voxs < 0.0
    eps = torch.tensor(1e-5, device=voxs.device)
    vx_max = eps if pos.sum().item() == 0 else flatten_voxs[pos].max()
    vx_min = eps if neg.sum().item() == 0 else flatten_voxs[neg].min().abs()
    flatten_voxs = flatten_voxs.clone()
    flatten_voxs[pos] = flatten_voxs[pos] / vx_max
    flatten_voxs[neg] = flatten_voxs[neg] / -vx_min
    return flatten_voxs.view(b, n, c, h, w)


def _voxel_augment_no_invert(
    voxs: torch.Tensor, rescaled: bool = False, num_bins: int = 10
) -> torch.Tensor:
    """DEVO's voxel_augment without the polarity flip, which would contradict the RGB."""
    if not rescaled:
        voxs = _rescale(voxs)
    import torchvision.transforms.functional as TF  # lazy: training-only voxel aug

    ops = [
        TF.adjust_brightness,
        TF.adjust_contrast,
        TF.posterize,
        TF.adjust_saturation,
        TF.adjust_sharpness,
        TF.solarize,
    ]
    factors = [
        torch.linspace(0.1, 0.2, num_bins),
        torch.linspace(0.05, 0.2, num_bins),
        8 - (torch.arange(num_bins) / ((num_bins - 1) / 4)).round().int(),
        torch.linspace(0.05, 0.2, num_bins),
        torch.linspace(0.9, 2.0, num_bins),
        torch.linspace(0, 30, num_bins).round().int(),
    ]
    idx = torch.randint(len(ops), (1,)).item()
    factor = factors[idx][torch.randint(num_bins, (1,)).item()]
    evs = evs2rgb(voxs)
    evs = (255 * evs).to(torch.uint8)
    flat = evs.flatten(0, 2)
    flat = ops[idx](flat, factor)
    evs = flat.view(*evs.shape).to(torch.float32) / 255
    return voxel_std(rgb2evs(evs))


# Re-exported for callers; works as both a context manager and a decorator.
autocast = functools.partial(torch.amp.autocast, "cuda")


def _normalize_voxel(voxel: torch.Tensor) -> torch.Tensor:
    """Per-frame standardization of the event voxel grid (DEVO's `std`)."""
    return voxel_std(voxel, sequence=False)


class DAPEVONet(nn.Module):
    """DAPEVO: two feature encoders and one fused update operator.

    Submodule names are the checkpoint prefixes: `patchify_rgb`, `patchify_evt`,
    `fuse_inp` (per-patch context fusion) and `update`.
    """

    def __init__(
        self,
        *,
        P: int = 3,
        event_voxel_bins: int = 5,
        event_patch_selector: str = "scorer",
        event_fnet_dim: int = 32,
        rand_voxel_aug: bool = False,
        gate_override: float | None = None,
    ) -> None:
        super().__init__()
        self.P = P
        self.DIM = DIM
        self.RES = 4

        sel = SelectionMethod(str(event_patch_selector).lower())

        self.update = Update(P, gate_override=gate_override)

        self.patchify_rgb = PatchifierRGB(patch_size=P)
        self.patchify_evt = PatchifierEvent(
            patch_size=P,
            dim_inet=DIM,
            dim_fnet=128,
            dim=event_fnet_dim,
            patch_selector=sel,
            bins=event_voxel_bins,
        )
        self.fuse_inp = ContextFusion(DIM)

        self.event_voxel_bins = event_voxel_bins
        self.event_patch_selector = sel
        self.rand_voxel_aug = rand_voxel_aug

    def patchify(
        self,
        images: torch.Tensor,
        voxels: torch.Tensor,
        M: int,
        disps: torch.Tensor | None = None,
        *,
        selector: str = "random",
        drop_modality: str | None = None,
        has_evt: torch.Tensor | None = None,
    ):
        """Extract `M` patches per frame, each with an RGB and an event descriptor.

        `images` `(b, n, 3, H, W)` and `voxels` `(b, n, V, H, W)` are already normalized.
        Both descriptors are sampled at the same centroids, so the two sensors must be
        registered. `selector` is 'random' or 'event_scorer'; `drop_modality` ('rgb' /
        'evt') zeroes that modality's context. `images=None` (no RGB) gives the raw event
        context; `has_evt`, a `(b, n)` bool mask, marks frames with an empty event window.

        Returns `(fmap_rgb, fmap_evt, gmap_rgb, gmap_evt, imap, patches)`, with `imap`
        already fused, `(b, M*n, DIM, 1, 1)`.
        """
        P = self.P
        device = voxels.device

        # `images=None` is an event-only packet: the RGB encoder does not run.
        have_rgb = images is not None
        fmap_rgb = self.patchify_rgb.fnet(images) / 4.0 if have_rgb else None
        imap_rgb = self.patchify_rgb.inet(images) / 4.0 if have_rgb else None
        fmap_evt = self.patchify_evt.fnet(voxels) / 4.0
        imap_evt = self.patchify_evt.inet(voxels) / 4.0

        b, n, _c, h, w = (fmap_rgb if have_rgb else fmap_evt).shape

        sel = str(selector).lower()
        if sel == "event_scorer":
            if not hasattr(self.patchify_evt, "scorer"):
                raise RuntimeError(
                    "patch_selector='event_scorer' requires the event patchifier "
                    "to have been built with event_patch_selector='scorer'."
                )
            scores = torch.sigmoid(self.patchify_evt.scorer(voxels))  # (b, n, h-2, w-2)
            selector_fn = PatchSelector(grid=True)
            x, y = selector_fn(scores, M)
            # The scorer map is (h-2, w-2): shift by 1 into feature-map coords.
            x = (x + 1).clamp(min=1, max=w - 2)
            y = (y + 1).clamp(min=1, max=h - 2)
        elif sel == "random":
            x = torch.randint(1, w - 1, size=[n, M], device=device)
            y = torch.randint(1, h - 1, size=[n, M], device=device)
        else:
            raise ValueError(
                f"unknown fused patch selector {selector!r} (expected 'random' or 'event_scorer')"
            )

        coords = torch.stack([x, y], dim=-1).float()

        gmap_evt = altcorr.patchify(fmap_evt[0], coords, P // 2).view(b, -1, 128, P, P)
        ctx_evt = altcorr.patchify(imap_evt[0], coords, 0).view(b, -1, self.DIM)

        if have_rgb:
            gmap_rgb = altcorr.patchify(fmap_rgb[0], coords, P // 2).view(b, -1, 128, P, P)
            ctx_rgb = altcorr.patchify(imap_rgb[0], coords, 0).view(b, -1, self.DIM)
            if drop_modality == "rgb":
                ctx_rgb = torch.zeros_like(ctx_rgb)
            elif drop_modality == "evt":
                ctx_evt = torch.zeros_like(ctx_evt)

            # Per-frame mask -> per-patch (patches are frame-major).
            if has_evt is not None:
                m_evt = has_evt.reshape(b, n, 1).repeat_interleave(M, dim=1)
                ctx_evt = torch.where(m_evt, ctx_evt, torch.zeros_like(ctx_evt))
            imap = self.fuse_inp(ctx_rgb, ctx_evt)
        else:
            # No RGB descriptors; edges touching this frame have their gate clamped to events.
            gmap_rgb = torch.zeros(b, n * M, 128, P, P, device=device, dtype=gmap_evt.dtype)
            imap = ctx_evt

        imap = imap.view(b, -1, self.DIM, 1, 1)

        if disps is None:
            disps = torch.ones(b, n, h, w, device=device)
        grid, _ = coords_grid_with_index(disps, device=device)
        patches = altcorr.patchify(grid[0], coords, P // 2).view(b, -1, 3, P, P)

        return fmap_rgb, fmap_evt, gmap_rgb, gmap_evt, imap, patches

    # --- training

    @autocast(enabled=False)
    def forward(
        self,
        images: torch.Tensor,
        voxels: torch.Tensor,
        poses: SE3,
        disps: torch.Tensor,
        intrinsics: torch.Tensor,
        *,
        M: int = 96,
        STEPS: int = 18,
        structure_only: bool = False,
        patch_selector: str = "random",
        drop_modality: str | None = None,
        event_only: bool = False,
    ):
        """Unrolled training forward; returns the per-step supervision tuples.

        Inputs follow the DPVO/DEVO convention:

            images:     (B, N, 3, H, W)  uint8/float in [0, 255]
            voxels:     (B, N, V, H, W)  float, raw event-voxel counts
            poses:      SE3 of (B, N, 7), world-to-camera
            disps:      (B, N, H, W)     float, 1 / depth
            intrinsics: (B, N, 4)        float, (fx, fy, cx, cy)

        `drop_modality` ('rgb' / 'evt') zeroes one modality's context and correlation.
        `event_only=True` is stage 1: the event patchifier places the patches and the gate
        is clamped to events.
        """
        if M <= 0:
            raise ValueError(f"forward needs M > 0; got {M}")

        voxels = _normalize_voxel(voxels)
        if self.training and self.rand_voxel_aug:
            if np.random.rand() < 0.33:
                voxels = _voxel_augment_no_invert(voxels)
            if np.random.rand() < 0.5:
                voxels = voxels * float(np.random.uniform(0.5, 2.0))
            if np.random.rand() < 0.5:
                voxels = voxels + torch.randn_like(voxels) * float(np.random.uniform(0.0, 0.1))

        intrinsics = intrinsics / self.RES
        disps_q = disps[:, :, 1::4, 1::4].float()

        if event_only:
            return self._forward_event_only(
                voxels,
                poses,
                disps_q,
                intrinsics,
                M=M,
                STEPS=STEPS,
                structure_only=structure_only,
            )

        images = 2 * (images / 255.0) - 0.5
        device = images.device
        b, N = images.shape[:2]

        fmap_r, fmap_e, gmap_rgb, gmap_evt, imap, patches = self.patchify(
            images,
            voxels,
            M,
            disps_q,
            selector=patch_selector,
            drop_modality=drop_modality,
        )
        ix = torch.arange(N, device=device).view(N, 1).repeat(1, M).reshape(-1)

        # One CorrBlock per modality, each querying its own pyramid at the same location.
        corr_rgb_blk = CorrBlock(fmap_r, gmap_rgb)
        corr_evt_blk = CorrBlock(fmap_e, gmap_evt)
        drop_rgb = drop_modality == "rgb"
        drop_evt = drop_modality == "evt"

        def corr_fn(kk: torch.Tensor, jj: torch.Tensor, coords1: torch.Tensor) -> torch.Tensor:
            """Correlate every edge against both pyramids; `Update` splits and gates them."""
            c_rgb = corr_rgb_blk(kk, jj, coords1)
            c_evt = corr_evt_blk(kk, jj, coords1)
            if drop_rgb:
                c_rgb = torch.zeros_like(c_rgb)
            elif drop_evt:
                c_evt = torch.zeros_like(c_evt)
            return torch.cat([c_rgb, c_evt], dim=-1)

        return self._train_rollout(
            poses,
            intrinsics,
            patches,
            imap,
            ix,
            corr_fn,
            fmap_ref=fmap_r,
            M=M,
            N=N,
            b=b,
            device=device,
            STEPS=STEPS,
            structure_only=structure_only,
        )

    def _forward_event_only(self, voxels, poses, disps_q, intrinsics, *, M, STEPS, structure_only):
        """Event-only rollout (stage 1): the event patchifier places its own patches.

        The RGB half of the correlation volume is zeros and every edge is marked
        RGB-invalid, so the gate is clamped to 1.
        """
        device = voxels.device
        b, N = voxels.shape[:2]

        out = self.patchify_evt(voxels, patches_per_image=M, disps=disps_q)
        scores = None
        if self.event_patch_selector == SelectionMethod.SCORER and self.training:
            fmap_e, gmap_e, imap, patches, _, scores = out
        else:
            fmap_e, gmap_e, imap, patches, _ = out

        ix = torch.arange(N, device=device).view(N, 1).repeat(1, M).reshape(-1)
        corr_evt_blk = CorrBlock(fmap_e, gmap_e)

        def corr_fn(kk, jj, coords1):
            c_evt = corr_evt_blk(kk, jj, coords1)
            return torch.cat([torch.zeros_like(c_evt), c_evt], dim=-1)

        no_rgb = torch.zeros(b, N, dtype=torch.bool, device=device)
        all_evt = torch.ones(b, N, dtype=torch.bool, device=device)
        return self._train_rollout(
            poses,
            intrinsics,
            patches,
            imap,
            ix,
            corr_fn,
            fmap_ref=fmap_e,
            M=M,
            N=N,
            b=b,
            device=device,
            STEPS=STEPS,
            structure_only=structure_only,
            scores=scores,
            has_rgb=no_rgb,
            has_evt=all_evt,
        )

    def _train_rollout(
        self,
        poses,
        intrinsics,
        patches,
        imap,
        ix,
        corr_fn,
        *,
        fmap_ref,
        M: int,
        N: int,
        b: int,
        device,
        STEPS: int,
        structure_only: bool,
        scores=None,
        has_rgb=None,
        has_evt=None,
    ):
        """Unrolled training rollout, following DPVO's `net.py`; returns the list of loss inputs.

        It starts on the first 8 frames and, from iteration 8 on, adds one frame per
        iteration. Each iteration reprojects, correlates, runs the update operator and two
        BA steps, then stores the supervision tuple.

        `has_rgb` / `has_evt` are per-frame `(b, N)` modality masks and must be the same for
        every batch row (row 0 is used). An edge can use a modality only if both its
        endpoints carry it.
        """
        _, N_dim, c, h, w = fmap_ref.shape
        p = self.P

        # Per-frame -> flat `(N,)`, from batch row 0.
        frame_rgb = None if has_rgb is None else has_rgb[0].reshape(-1)
        frame_evt = None if has_evt is None else has_evt[0].reshape(-1)

        def _edge_valid(ii_e, jj_e):
            """Per-edge modality validity: both endpoints must carry the modality."""
            r = None if frame_rgb is None else (frame_rgb[ii_e] & frame_rgb[jj_e])
            e = None if frame_evt is None else (frame_evt[ii_e] & frame_evt[jj_e])
            return r, e

        patches_gt = patches.clone()
        Ps = poses

        # Random-depth init for the first 8 frames' patches (BA must learn depth).
        d = patches[..., 2, p // 2, p // 2]
        patches = set_depth(patches, torch.rand_like(d))

        kk, jj = flatmeshgrid(
            torch.where(ix < 8)[0],
            torch.arange(0, 8, device=device),
            indexing="ij",
        )
        ii = ix[kk]

        imap_v = imap.view(b, -1, self.DIM)
        net = torch.zeros(b, len(kk), self.DIM, device=device, dtype=torch.float)

        Gs = SE3.IdentityLike(poses)
        if structure_only:
            Gs.data[:] = poses.data[:]

        traj = []
        bounds = [-64, -64, w + 64, h + 64]

        while len(traj) < STEPS:
            Gs = Gs.detach()
            patches = patches.detach()

            n = ii.max() + 1
            if len(traj) >= 8 and n < N:
                # Admit frame n with forward and backward edges.
                if not structure_only:
                    Gs.data[:, n] = Gs.data[:, n - 1]
                kk1, jj1 = flatmeshgrid(
                    torch.where(ix < n)[0],
                    torch.arange(n, n + 1, device=device),
                    indexing="ij",
                )
                kk2, jj2 = flatmeshgrid(
                    torch.where(ix == n)[0],
                    torch.arange(0, n + 1, device=device),
                    indexing="ij",
                )

                ii = torch.cat([ix[kk1], ix[kk2], ii])
                jj = torch.cat([jj1, jj2, jj])
                kk = torch.cat([kk1, kk2, kk])

                net1 = torch.zeros(b, len(kk1) + len(kk2), self.DIM, device=device)
                net = torch.cat([net1, net], dim=1)

                if np.random.rand() < 0.1:
                    k = (ii != (n - 4)) & (jj != (n - 4))
                    ii = ii[k]
                    jj = jj[k]
                    kk = kk[k]
                    net = net[:, k]

                # Median-depth init for newly added patches.
                patches[:, ix == n, 2] = torch.median(patches[:, (ix == n - 1) | (ix == n - 2), 2])
                n = ii.max() + 1

            coords = pops.transform(Gs, patches, intrinsics, ii, jj, kk)
            coords1 = coords.permute(0, 1, 4, 2, 3).contiguous()

            corr = corr_fn(kk, jj, coords1)
            ctx = imap_v[:, kk]
            rgb_valid, evt_valid = _edge_valid(ii, jj)
            net, (delta, weight, _) = self.update(
                net,
                ctx,
                corr,
                ii,
                jj,
                kk,
                rgb_valid=rgb_valid,
                evt_valid=evt_valid,
            )

            lmbda = 1e-4
            target = coords[..., p // 2, p // 2, :] + delta

            ep = 10
            for _itr in range(2):
                Gs, patches = BA(
                    Gs,
                    patches,
                    intrinsics,
                    target,
                    weight,
                    lmbda,
                    ii,
                    jj,
                    kk,
                    bounds,
                    ep=ep,
                    fixedp=1,
                    structure_only=structure_only,
                )

            kl = torch.as_tensor(0)
            dij = (ii - jj).abs()
            k = (dij > 0) & (dij <= 2)

            if self.event_patch_selector == SelectionMethod.SCORER and scores is not None:
                # DEVO's "full + close" pair, so `scorer_loss` can be computed.
                coords_full = pops.transform(Gs, patches, intrinsics, ii, jj, kk)
                coords_gt_full, valid_full = pops.transform(
                    Ps, patches_gt, intrinsics, ii, jj, kk, valid=True
                )
                coords_c = pops.transform(Gs, patches, intrinsics, ii[k], jj[k], kk[k])
                coords_gt_c, valid_c = pops.transform(
                    Ps, patches_gt, intrinsics, ii[k], jj[k], kk[k], valid=True
                )
                k_full = (dij > 0) & (dij <= 16)
                traj.append(
                    (
                        valid_c,
                        coords_c,
                        coords_gt_c,
                        Gs[:, :n],
                        Ps[:, :n],
                        kl,
                        scores,
                        valid_full[0, k_full],
                        coords_full.detach()[0, k_full],
                        coords_gt_full.detach()[0, k_full],
                        weight.detach()[0, k_full],
                        kk[k_full],
                        dij[k_full],
                        kk[k],  # idx 13: close-edge kk_c
                    )
                )
            else:
                coords_c = pops.transform(Gs, patches, intrinsics, ii[k], jj[k], kk[k])
                coords_gt_c, valid_c, _ = pops.transform(
                    Ps, patches_gt, intrinsics, ii[k], jj[k], kk[k], jacobian=True
                )
                traj.append((valid_c, coords_c, coords_gt_c, Gs[:, :n], Ps[:, :n], kl, kk[k]))

        return traj


# --- checkpoint loading


def load_state_dict(ckpt_path: str, *, weights_only: bool = True) -> "dict[str, torch.Tensor]":
    """Read a checkpoint into a plain state dict.

    Unwraps `model_state_dict`, strips the `module.` prefix and drops DPVO's
    `update.lmbda`. Pass `weights_only=False` only for checkpoints written by the
    training recipes, which also hold optimizer and scheduler state.
    """
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=weights_only)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    return {k.replace("module.", ""): v for k, v in payload.items() if "update.lmbda" not in k}


def load_checkpoint(
    net: nn.Module, ckpt_path: str, *, verbose: bool = True, weights_only: bool = True
) -> None:
    """Load a trained DAPEVO checkpoint; every key must match the network.

    The exception is the event scorer, which a network built with
    `event_patch_selector='random'` does not have.
    """
    sd = load_state_dict(ckpt_path, weights_only=weights_only)
    scorer = "patchify_evt.scorer."
    if not any(k.startswith(scorer) for k in net.state_dict()):
        sd = {k: v for k, v in sd.items() if not k.startswith(scorer)}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"{ckpt_path} does not match the network ({len(missing)} missing, "
            f"{len(unexpected)} unexpected keys; missing[:3]={missing[:3]}, "
            f"unexpected[:3]={unexpected[:3]}). Check `arch` and `event_voxel_bins`."
        )
    if verbose:
        print(f"[dapevo] checkpoint {ckpt_path}: loaded {len(sd)} tensors")


def load_dpvo_warm_start(net: nn.Module, ckpt_path: str, *, verbose: bool = True) -> int:
    """Warm-start `patchify_rgb` and `update` from a DPVO release checkpoint (stage 1).

    Returns the number of tensors loaded. Raises if the `update.*` keys do not match,
    apart from the `gate`, which DPVO does not have.
    """
    sd = load_state_dict(ckpt_path)
    mapped = {
        f"patchify_rgb.{k[len('patchify.') :]}": v
        for k, v in sd.items()
        if k.startswith("patchify.")
    }
    mapped.update({k: v for k, v in sd.items() if k.startswith("update.")})
    if not mapped:
        raise ValueError(f"{ckpt_path}: no `patchify.*` or `update.*` keys found")

    result = net.load_state_dict(mapped, strict=False)
    fusion_only = ("update.gate.",)
    missing = [
        k for k in result.missing_keys if k.startswith("update.") and not k.startswith(fusion_only)
    ]
    unexpected = [k for k in result.unexpected_keys if k.startswith("update.")]
    if missing or unexpected:
        raise ValueError(
            f"{ckpt_path}: the update operator does not match this checkpoint "
            f"({len(missing)} missing, {len(unexpected)} unexpected). "
            f"missing[:5]={missing[:5]} unexpected[:5]={unexpected[:5]}"
        )
    if verbose:
        print(f"[dapevo] DPVO warm start {ckpt_path}: loaded={len(mapped)}")
    return len(mapped)


# --- RGB-only DPVO baseline (`arch: dpvo`)


class UpdateRGB(Update):
    """DPVO's update operator: `Update` over a single correlation volume, without the gate."""

    def __init__(self, p, dim=DIM):
        super().__init__(p, dim=dim, gate_override=None)
        del self.gate
        # One volume in, not two; read by `DAPEVOTracker.warmup()`.
        self.corr_in_width = self.corr_width

    def fuse_corr(self, corr, rgb_valid=None, evt_valid=None):
        """Encode the single volume; returns `(embedding, None)`. The masks are ignored."""
        return self.corr(corr), None


class DPVONet(nn.Module):
    """DPVO: one RGB patchifier and one update operator, under DAPEVO's submodule names."""

    def __init__(self, *, P: int = 3) -> None:
        super().__init__()
        self.P = P
        self.DIM = DIM
        self.RES = 4

        self.patchify_rgb = PatchifierRGB(patch_size=P)
        self.update = UpdateRGB(P)

    def patchify(self, images: torch.Tensor, M: int, disps: torch.Tensor | None = None):
        """Extract `M` patches per frame from normalized `images` `(b, n, 3, H, W)`.

        Returns `(fmap_rgb, None, gmap_rgb, None, imap, patches)`, the layout of
        `DAPEVONet.patchify` with the event slots None.
        """
        fmap, gmap, imap, patches, _index = self.patchify_rgb(
            images, patches_per_image=M, disps=disps
        )
        return fmap, None, gmap, None, imap, patches

    def forward(self, *args, **kwargs):
        """Not implemented: an inference-only baseline that uses DPVO's released weights."""
        raise NotImplementedError(
            "DPVONet is inference-only (arch='dpvo'); training goes through DAPEVONet."
        )


def load_dpvo_checkpoint(net: nn.Module, ckpt_path: str, *, verbose: bool = True) -> int:
    """Load DPVO weights into a `DPVONet`; returns the number of tensors loaded.

    Accepts DPVO's `patchify.*` keys or DAPEVO's `patchify_rgb.*`; a DAPEVO checkpoint's
    fusion and event parameters are dropped. Missing keys raise.
    """
    sd = load_state_dict(ckpt_path)

    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("patchify."):  # DPVO's own naming
            mapped[f"patchify_rgb.{k[len('patchify.') :]}"] = v
        elif k.startswith(("patchify_rgb.", "update.")):
            mapped[k] = v
    if not mapped:
        raise ValueError(f"{ckpt_path}: no `patchify.*`, `patchify_rgb.*` or `update.*` keys found")

    result = net.load_state_dict(mapped, strict=False)
    # Fusion parameters a DAPEVO checkpoint carries and this architecture does not.
    fusion_only = ("update.gate.",)
    unexpected = [k for k in result.unexpected_keys if not k.startswith(fusion_only)]
    if result.missing_keys or unexpected:
        raise ValueError(
            f"{ckpt_path}: does not match DPVONet "
            f"({len(result.missing_keys)} missing, {len(unexpected)} unexpected). "
            f"missing[:5]={result.missing_keys[:5]} unexpected[:5]={unexpected[:5]}"
        )

    n_bound = len(mapped) - len(result.unexpected_keys)
    if verbose:
        print(f"[dapevo] DPVO checkpoint {ckpt_path}: loaded={n_bound}")
    return n_bound
