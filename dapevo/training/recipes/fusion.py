"""Stage 2: train the fusion weights on top of the pretrained branches.

  - `patchify_rgb` (DPVO) and `patchify_evt` (stage 1) stay frozen.
  - `update.gate` and `fuse_inp`, the fusion weights, train from step 0.
  - The rest of `update.*` is frozen until `unfreeze_update_at`, then trains at a
    lower learning rate.

Input degradation starts at `degrade_start_step`.
Selected by `recipe: fusion`; see `configs/train/stage2_fusion.yaml`.
"""

from __future__ import annotations

import dataclasses
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from tqdm import tqdm

from dapevo.models.vonet import DAPEVONet, load_checkpoint
from dapevo.ops.lietorch import SE3
from dapevo.stream import degradations as degr
from dapevo.training.config import FusionStageConfig
from dapevo.training.data import make_loader
from dapevo.training.dataset_tartan_event import TartanEventDataset
from dapevo.training.loggers import Logger, WandbRun
from dapevo.training.metrics import _traj_to_metrics
from dapevo.training.optim import (
    G_FUSION,
    G_UPDATE_CORE,
    G_UPDATE_HEADS,
    LRView,
    assert_fused_phase,
    build_param_groups,
    set_group_lrs_phased,
)

_UPDATE_GROUPS = (G_UPDATE_HEADS, G_UPDATE_CORE)


def _set_update_trainable(net: torch.nn.Module, trainable: bool) -> None:
    """Set `requires_grad` on the pretrained update operator; the gate stays trainable."""
    for name, p in net.named_parameters():
        if not name.startswith("update."):
            continue
        if name.startswith("update.gate."):
            continue  # fusion weights: always trainable
        p.requires_grad_(trainable)


# Validation mode -> the modality it drops.
_VAL_MODES = {"joint": None, "rgb_only": "evt", "event_only": "rgb"}


@torch.no_grad()
def _run_validation(
    net,
    val_loader,
    *,
    total_steps,
    wb,
    M,
    val_iters,
    unroll_steps,
    p2,
    flow_weight,
    pose_weight,
    base_seed,
    hard_scenarios=(),
    hard_modes=("joint", "rgb_only", "event_only"),
    hard_params=None,
) -> Dict[str, float]:
    """Evaluate every validation condition on the same clips; return the mean metrics.

    Clean conditions are logged as `val/<mode>` (joint, rgb_only, event_only), hard
    scenarios as `val_hard/<scenario>/<mode>`. A scenario is seeded by (scenario,
    sequence, base_seed), so a clip is degraded the same way at every checkpoint.
    """
    net.eval()
    rng_state = torch.get_rng_state()

    # (log prefix, scenario or None, drop_modality)
    conditions = [(f"val/{m}", None, d) for m, d in _VAL_MODES.items()]
    for sc in hard_scenarios:
        for m in hard_modes:
            conditions.append((f"val_hard/{sc}/{m}", sc, _VAL_MODES[m]))

    agg: Dict[str, Dict[str, list]] = {prefix: defaultdict(list) for prefix, *_ in conditions}
    n_clips = 0

    for it, blob in enumerate(val_loader):
        if it >= val_iters:
            break
        scene_id = blob[-1]
        if isinstance(scene_id, (list, tuple)):
            scene_id = scene_id[0]
        images0, voxels0, poses, disps, intrinsics = [
            x.cuda(non_blocking=True).float() for x in blob[:-1]
        ]
        poses_se3 = SE3(poses).inv()
        clip_seed = base_seed + 1_000_003 * (it + 1)

        for prefix, scenario, drop in conditions:
            if scenario is None:
                im, vx = images0, voxels0
            else:
                f, v = degr.apply_hard_scenario(
                    images0[0],
                    voxels0[0],
                    scenario,
                    str(scene_id),
                    base_seed,
                    params=hard_params,
                )
                im, vx = f[None], v[None]
            # Same seed for every condition of a clip, so the patch centroids match.
            torch.manual_seed(clip_seed)
            traj = net(
                im,
                vx,
                poses_se3,
                disps,
                intrinsics,
                M=M,
                STEPS=unroll_steps,
                structure_only=False,
                drop_modality=drop,
            )
            _, metrics = _traj_to_metrics(
                traj,
                p2,
                False,
                M,
                flow_weight,
                pose_weight,
                0.0,
            )
            for mk, mv in metrics.items():
                agg[prefix][mk].append(float(mv))
        n_clips += 1

    torch.set_rng_state(rng_state)
    net.train()

    out = {
        f"{prefix}/{mk}": float(np.mean(vs))
        for prefix, d in agg.items()
        for mk, vs in d.items()
        if vs
    }
    if out:
        _suffix = "/error/translation"
        summary = " ".join(
            f"{k[: -len(_suffix)]}={v:.4f}" for k, v in sorted(out.items()) if k.endswith(_suffix)
        )
        print(f"[val] step={total_steps} clips={n_clips}")
        print(f"      {summary}")
        if wb.enabled:
            wb.log(out, step=total_steps)
    return out


def run(cfg: FusionStageConfig) -> None:
    """Run the fusion training stage."""
    cfg.require("name", "data_root", "prevox_root")
    name = cfg.name
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    M = cfg.M

    # Data. Joint mode: the fused model always needs both modalities.
    print(f"[data] indexing sequences under {cfg.prevox_root} ...", flush=True)
    db = TartanEventDataset(
        data_root=cfg.data_root,
        prevox_root=cfg.prevox_root,
        train_split=cfg.train_split or None,
        n_frames=cfg.n_frames,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        crop_size=cfg.crop_size,
        augment=cfg.augment,
        flow_graph_coarsen=cfg.flow_graph_coarsen,
        mode="joint",
    )
    if len(db) == 0:
        raise RuntimeError("Empty dataset — check data_root / prevox_root / train_split.")
    print(f"[data] {len(db)} clip-starts across {len(db.sequences)} sequences")
    loader = make_loader(db, cfg, train=True)

    val_loader = None
    if cfg.val_split:
        val_db = TartanEventDataset(
            data_root=cfg.data_root,
            prevox_root=cfg.prevox_root,
            train_split=cfg.val_split,
            n_frames=cfg.n_frames,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
            crop_size=cfg.crop_size,
            augment=False,
            flow_graph_coarsen=cfg.flow_graph_coarsen,
            mode="joint",
        )
        val_loader = make_loader(val_db, cfg, train=False)
        print(f"[data] val: {len(val_db)} clip-starts across {len(val_db.sequences)} sequences")

    # Network
    print("[model] building the network ...", flush=True)
    net = DAPEVONet(
        P=cfg.P,
        event_voxel_bins=cfg.event_voxel_bins,
        event_patch_selector=cfg.event_patch_selector,
        event_fnet_dim=cfg.event_fnet_dim,
        rand_voxel_aug=cfg.rand_voxel_aug,
    )
    net.cuda().train()

    # Init. The stage-1 checkpoint holds every pretrained weight (DPVO's `patchify_rgb`
    # and `update`, the trained `patchify_evt`) and the fusion weights at their init.
    init_mode = cfg.init.lower()
    if init_mode == "stage1":
        cfg.require("stage1_ckpt")
        load_checkpoint(net, cfg.stage1_ckpt, verbose=True, weights_only=False)
    elif init_mode == "resume":
        cfg.require("resume_ckpt")
        load_checkpoint(net, cfg.resume_ckpt, verbose=True, weights_only=False)
    else:
        raise ValueError(f"fusion recipe expects init in {{stage1, resume}}, got {init_mode!r}")

    # Optimizer
    steps = cfg.steps
    unfreeze_at = cfg.unfreeze_update_at
    degrade_start = cfg.degrade_start_step

    base_lrs = {
        G_FUSION: cfg.lr_fusion,
        G_UPDATE_HEADS: cfg.lr_update_heads,
        G_UPDATE_CORE: cfg.lr_update_core,
    }
    # Both patchifiers stay frozen for the whole run.
    param_groups = build_param_groups(
        net,
        base_lrs,
        include_core=True,
        include_heads=True,
        include_fusion=True,
        include_evt_patch=False,
    )
    optimizer = torch.optim.AdamW(param_groups, lr=base_lrs[G_FUSION], weight_decay=1e-6)

    update_trainable = unfreeze_at <= 0
    _set_update_trainable(net, update_trainable)
    assert_fused_phase(net, update_trainable=update_trainable)
    print(
        "[optim] groups: "
        + ", ".join(
            f"{pg['name']}({sum(p.numel() for p in pg['params'])} params, base_lr={pg['base_lr']:.1e})"
            for pg in param_groups
        )
    )
    print(
        f"[optim] update body {'trainable from step 0' if update_trainable else f'frozen until step {unfreeze_at}'}; "
        f"degradation from step {degrade_start}"
    )

    _resume_step = 0
    if init_mode == "resume":
        ck = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            if "optimizer_state_dict" in ck:
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            _resume_step = int(ck.get("steps", 0))
            print(f"[resume] continuing from step {_resume_step}")

    logger = Logger(name, LRView(optimizer))
    wb = WandbRun(cfg)

    # Hyperparameters
    unroll_steps = cfg.unroll_steps
    flow_weight = cfg.flow_weight
    pose_weight = cfg.pose_weight
    structure_only_iters = cfg.structure_only_iters
    clip = cfg.clip
    save_every = cfg.save_every
    warmup_steps = max(1, int(steps * cfg.pct_start))
    p_drop_rgb = cfg.modality_dropout_rgb
    p_drop_evt = cfg.modality_dropout_evt
    selector_prob = cfg.selector_prob  # P(event_scorer) per clip

    seed = cfg.seed
    rng = np.random.RandomState(seed)
    P = int(net.P)
    p2 = P * P

    val_kwargs = dict(
        M=M,
        val_iters=cfg.val_iters,
        unroll_steps=unroll_steps,
        p2=p2,
        flow_weight=flow_weight,
        pose_weight=pose_weight,
        base_seed=seed,
        hard_scenarios=tuple(cfg.val_hard_scenarios or ()),
        hard_modes=tuple(cfg.val_hard_modes),
        hard_params=cfg.hard_params,
    )
    # Clips are sampled with numpy's global RNG. Only with `val_num_workers: 0` does that
    # happen in this process, where it can be reseeded for identical clips every pass.
    val_deterministic = cfg.val_num_workers == 0
    if val_loader is not None and not val_deterministic:
        print(
            "[val] NOTE: val_num_workers > 0 -- val clips will differ between "
            "checkpoints (set val_num_workers: 0 for comparable curves)"
        )

    def _validate(step: int) -> None:
        if val_deterministic:
            np.random.seed(seed)  # identical clip draw at every checkpoint
        _run_validation(net, val_loader, total_steps=step, wb=wb, **val_kwargs)

    if val_loader is not None and cfg.val_at_step_zero:
        print("[val] step 0 (designed init — should track like DPVO on RGB)")
        _validate(0)

    # Training loop
    total_steps = _resume_step
    wandb_log_every = cfg.wandb_log_every
    print(f"[train] {name}: steps {total_steps} -> {steps}", flush=True)
    pbar = tqdm(total=steps, initial=total_steps, desc=name, unit="step", dynamic_ncols=True)

    while total_steps < steps:
        for data_blob in loader:
            if total_steps >= steps:
                break
            step_t0 = time.time()

            # Release the pretrained update operator.
            if not update_trainable and total_steps >= unfreeze_at:
                update_trainable = True
                _set_update_trainable(net, True)
                assert_fused_phase(net, update_trainable=True)
                print(f"[train] step {total_steps}: unfroze the update operator")

            scene_id = data_blob[-1]
            images, voxels, poses, disps, intrinsics = [
                x.cuda(non_blocking=True).float() for x in data_blob[:-1]
            ]

            # Modality dropout per clip: at most one stream is dropped.
            drop = None
            u = rng.rand()
            if u < p_drop_rgb:
                drop = "rgb"
            elif u < p_drop_rgb + p_drop_evt:
                drop = "evt"

            # Input degradation, on top of any dropout.
            tag = ""
            if total_steps >= degrade_start:
                images, voxels, tag = degr.apply_training_degradation(
                    images,
                    voxels,
                    "joint",
                    rng,
                    cfg,
                )

            selector = "event_scorer" if rng.rand() < selector_prob else "random"

            optimizer.zero_grad(set_to_none=True)
            so = total_steps < structure_only_iters
            poses_se3 = SE3(poses).inv()

            traj = net(
                images,
                voxels,
                poses_se3,
                disps,
                intrinsics,
                M=M,
                STEPS=unroll_steps,
                structure_only=so,
                patch_selector=selector,
                drop_modality=drop,
            )
            loss, metrics = _traj_to_metrics(
                traj,
                p2,
                False,
                M,
                flow_weight,
                pose_weight,
                0.0,
                structure_only=so,
            )

            if torch.isnan(loss).item():
                print(f"NaN loss at step {total_steps}; scene={scene_id}")
                optimizer.zero_grad(set_to_none=True)
                total_steps += 1
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad], clip
            )
            cur_lrs = set_group_lrs_phased(
                optimizer,
                total_steps,
                steps,
                warmup_steps,
                start_steps={g: unfreeze_at for g in _UPDATE_GROUPS},
            )
            optimizer.step()
            total_steps += 1

            logger.push(metrics)
            pbar.set_postfix(
                {
                    "loss": f"{metrics['loss/total']:.4f}",
                    "tr": f"{metrics['error/translation']:.4f}",
                    "lr": f"{cur_lrs.get(G_FUSION, 0.0):.1e}",
                    "drop": drop or "sync",
                }
            )
            pbar.update(1)

            if wb.enabled and (total_steps % wandb_log_every == 0):
                wb_metrics = dict(metrics)
                wb_metrics.update({f"train/lr_{k}": v for k, v in cur_lrs.items()})
                # gate/mean saturated at 0 means the event branch is being ignored.
                gate_mean = _last_gate_mean(net)
                if gate_mean is not None:
                    wb_metrics["gate/mean"] = gate_mean
                wb_metrics.update(
                    {
                        "train/grad_norm": float(grad_norm),
                        "train/step_time_s": time.time() - step_t0,
                        "train/update_trainable": int(update_trainable),
                        "train/degrading": int(total_steps >= degrade_start),
                        "train/drop_rgb": int(drop == "rgb"),
                        "train/drop_evt": int(drop == "evt"),
                        "train/gpu_mem_gb": torch.cuda.max_memory_allocated() / 1024**3,
                    }
                )
                wb.log(wb_metrics, step=total_steps)

            if total_steps % save_every == 0:
                torch.cuda.empty_cache()
                ckpt_path = out_dir / f"{name}_{total_steps:06d}.pth"
                torch.save(
                    {
                        "steps": total_steps,
                        "model_state_dict": net.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": dataclasses.asdict(cfg),
                    },
                    ckpt_path,
                )
                print(f"[ckpt] wrote {ckpt_path}")
                if val_loader is not None:
                    _validate(total_steps)
                torch.cuda.empty_cache()
                net.train()

    pbar.close()
    final_path = out_dir / f"{name}_final.pth"
    torch.save(
        {
            "steps": total_steps,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": dataclasses.asdict(cfg),
        },
        final_path,
    )
    print(f"[ckpt] wrote {final_path}")
    wb.finish()


def _last_gate_mean(net: DAPEVONet) -> "float | None":
    """Mean gate value from the most recent forward, if the operator recorded one."""
    g = getattr(net.update, "_last_gate_mean", None)
    return None if g is None else float(g)
