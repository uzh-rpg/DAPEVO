"""Stage 1: train the event patchifier from scratch against a frozen DPVO update operator.

Event-only: no RGB patches. AdamW with OneCycleLR, a structure-only warm-up and
gradient clipping, following DPVO and DEVO.
Selected by `recipe: event`; see `configs/train/stage1_event.yaml`.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import torch
from tqdm import tqdm

from dapevo.models.patch_selector import SelectionMethod
from dapevo.models.vonet import DAPEVONet, load_checkpoint, load_dpvo_warm_start
from dapevo.ops.lietorch import SE3
from dapevo.training.config import EventStageConfig
from dapevo.training.data import make_loader
from dapevo.training.dataset_tartan_event import TartanEventDataset
from dapevo.training.loggers import Logger, WandbRun
from dapevo.training.metrics import _traj_to_metrics, _validate
from dapevo.training.optim import (
    G_EVT_PATCH,
    G_EVT_SCORER,
    LRView,
    assert_update_frozen,
    build_param_groups,
)


def run(cfg: EventStageConfig) -> None:
    """Run the event-branch training stage."""
    cfg.require("name", "data_root", "prevox_root")
    name = cfg.name
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Event-only by construction.
    mode = "event_only"
    M_evt = cfg.M_evt

    # Data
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
        mode=mode,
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
            mode=mode,
        )
        val_loader = make_loader(val_db, cfg, train=False)
        print(f"[data] val: {len(val_db)} clip-starts across {len(val_db.sequences)} sequences")

    # Network. Voxel augmentation is switched on at `rand_voxel_aug_start_step`.
    rand_voxel_aug_cfg = cfg.rand_voxel_aug
    print("[model] building the network ...", flush=True)
    net = DAPEVONet(
        P=cfg.P,
        event_voxel_bins=cfg.event_voxel_bins,
        event_patch_selector=cfg.event_patch_selector,
        event_fnet_dim=cfg.event_fnet_dim,
        rand_voxel_aug=False,  # enabled in the training loop
    )
    net.cuda().train()

    init_mode = cfg.init.lower()
    if init_mode == "warm_start":
        # DPVO's released update operator, kept frozen.
        cfg.require("dpvo_ckpt")
        load_dpvo_warm_start(net, cfg.dpvo_ckpt)
    elif init_mode == "resume":
        cfg.require("resume_ckpt")
        load_checkpoint(net, cfg.resume_ckpt, weights_only=False)
    else:
        raise ValueError(f"stage1 expects init in {{warm_start, resume}}, got {init_mode!r}")

    # Optimizer and scheduler
    steps = cfg.steps
    base_lrs = {
        G_EVT_PATCH: cfg.lr_evt_patch,
        G_EVT_SCORER: cfg.lr_evt_scorer,
    }
    # Only the event patchifier and its scorer train; the update operator is frozen.
    param_groups = build_param_groups(net, base_lrs, include_core=False, include_heads=False)
    assert_update_frozen(net)
    print(
        "[optim] trainable groups: "
        + ", ".join(
            f"{pg['name']}({sum(p.numel() for p in pg['params'])} params, base_lr={pg['base_lr']:.1e})"
            for pg in param_groups
        )
    )
    optimizer = torch.optim.AdamW(param_groups, lr=base_lrs[G_EVT_PATCH], weight_decay=1e-6)

    # One-cycle schedule, as in DPVO and DEVO.
    max_lrs = [pg["base_lr"] for pg in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        total_steps=steps,
        pct_start=cfg.pct_start,
        cycle_momentum=False,
        anneal_strategy="linear",
    )

    _resume_step = 0
    if init_mode == "resume":
        ck = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        if isinstance(ck, dict) and "scheduler_state_dict" in ck:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        if isinstance(ck, dict) and "steps" in ck:
            _resume_step = int(ck["steps"])
            print(f"[resume] continuing from step {_resume_step}")

    logger = Logger(name, LRView(optimizer))

    wb = WandbRun(cfg)
    if wb.enabled and cfg.wandb_watch:
        wb.watch(net, log_freq=cfg.wandb_watch_freq)

    # Hyperparameters
    unroll_steps = cfg.unroll_steps
    flow_weight = cfg.flow_weight
    pose_weight = cfg.pose_weight
    scores_weight = cfg.scores_weight
    structure_only_iters = cfg.structure_only_iters
    rand_voxel_aug_start_step = cfg.rand_voxel_aug_start_step
    clip = cfg.clip
    save_every = cfg.save_every

    use_scorer = net.event_patch_selector == SelectionMethod.SCORER

    # Validation at step 0: the random-init baseline.
    if val_loader is not None and cfg.val_at_step_zero:
        print(f"[val] step 0 (random init) — running {cfg.val_iters} iterations")
        val0 = _validate(
            net,
            val_loader,
            val_iters=cfg.val_iters,
            M=M_evt,
            event_only=True,
            unroll_steps=unroll_steps,
            p2=int(net.P) ** 2,
            use_scorer=use_scorer,
            flow_weight=flow_weight,
            pose_weight=pose_weight,
            scores_weight=scores_weight,
        )
        print("[val] step=0 " + " ".join(f"{k}={v:.4f}" for k, v in val0.items()))
        if wb.enabled:
            wb.log(val0, step=0)

    # Training loop
    total_steps = _resume_step
    P = int(net.P)
    p2 = P * P
    wandb_log_every = cfg.wandb_log_every
    wandb_save_artifact = cfg.wandb_save_artifact

    print(f"[train] {name}: steps {total_steps} -> {steps}", flush=True)
    pbar = tqdm(total=steps, initial=total_steps, desc=name, unit="step", dynamic_ncols=True)
    while total_steps < steps:
        for data_blob in loader:
            if total_steps >= steps:
                break
            step_t0 = time.time()
            scene_id = data_blob[-1]
            data_blob = data_blob[:-1]
            images, voxels, poses, disps, intrinsics = [
                x.cuda(non_blocking=True).float() for x in data_blob
            ]

            if (
                rand_voxel_aug_cfg
                and not net.rand_voxel_aug
                and total_steps >= rand_voxel_aug_start_step
            ):
                net.rand_voxel_aug = True
                print(f"[train] step {total_steps}: enabling rand_voxel_aug")

            optimizer.zero_grad(set_to_none=True)
            so = total_steps < structure_only_iters
            poses_se3 = SE3(poses).inv()

            traj = net(
                images,
                voxels,
                poses_se3,
                disps,
                intrinsics,
                M=M_evt,
                event_only=True,
                STEPS=unroll_steps,
                structure_only=so,
            )

            loss, metrics = _traj_to_metrics(
                traj,
                p2,
                use_scorer,
                M_evt,
                flow_weight,
                pose_weight,
                scores_weight,
                structure_only=so,
            )

            if torch.isnan(loss).item():
                print(f"NaN loss at step {total_steps}; scene={scene_id}")
                optimizer.zero_grad(set_to_none=True)
                # Step the scheduler anyway, so it stays aligned with total_steps.
                scheduler.step()
                total_steps += 1
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad], clip
            )
            optimizer.step()
            scheduler.step()
            total_steps += 1
            step_dt = time.time() - step_t0

            logger.push(metrics)
            cur_lrs = {pg["name"]: pg["lr"] for pg in optimizer.param_groups}
            pbar.set_postfix(
                {
                    "loss": f"{metrics['loss/total']:.4f}",
                    "tr": f"{metrics['error/translation']:.4f}",
                    "ro": f"{metrics['error/rotation_rad']:.4f}",
                    "lr": f"{cur_lrs.get(G_EVT_PATCH, 0.0):.1e}",
                }
            )
            pbar.update(1)

            if wb.enabled and (total_steps % wandb_log_every == 0):
                wb_metrics = dict(metrics)
                wb_metrics.update({f"train/lr_{k}": v for k, v in cur_lrs.items()})
                wb_metrics.update(
                    {
                        "train/grad_norm": float(grad_norm),
                        "train/step_time_s": step_dt,
                        "train/structure_only": int(so),
                        "train/rand_voxel_aug": int(bool(net.rand_voxel_aug)),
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
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": dataclasses.asdict(cfg),
                    },
                    ckpt_path,
                )
                print(f"[ckpt] wrote {ckpt_path}")
                if wandb_save_artifact:
                    wb.save_artifact(ckpt_path, name=f"{name}_{total_steps:06d}")
                if val_loader is not None:
                    print(f"[val] running {cfg.val_iters} iterations")
                    val_metrics = _validate(
                        net,
                        val_loader,
                        val_iters=cfg.val_iters,
                        M=M_evt,
                        event_only=True,
                        unroll_steps=unroll_steps,
                        p2=p2,
                        use_scorer=use_scorer,
                        flow_weight=flow_weight,
                        pose_weight=pose_weight,
                        scores_weight=scores_weight,
                    )
                    print(
                        f"[val] step={total_steps} "
                        + " ".join(f"{k}={v:.4f}" for k, v in val_metrics.items())
                    )
                    if wb.enabled:
                        wb.log(val_metrics, step=total_steps)
                torch.cuda.empty_cache()
                net.train()

    pbar.close()

    final_path = out_dir / f"{name}_final.pth"
    torch.save(
        {
            "steps": total_steps,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": dataclasses.asdict(cfg),
        },
        final_path,
    )
    print(f"[ckpt] wrote {final_path}")
    if wandb_save_artifact:
        wb.save_artifact(final_path, name=f"{name}_final")
    wb.finish()
