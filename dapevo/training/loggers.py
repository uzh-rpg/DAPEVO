"""Training logs: running-average console + TensorBoard (`Logger`, from DPVO) and
optional Weights & Biases (`WandbRun`)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from dapevo.training.config import TrainConfig

try:
    import wandb  # noqa: F401

    _HAS_WANDB = True
except ImportError:  # wandb is optional
    wandb = None
    _HAS_WANDB = False


SUM_FREQ = 100


class Logger:
    """Accumulates per-step metrics and flushes their mean every SUM_FREQ steps."""

    def __init__(self, name, scheduler):
        self.total_steps = 0
        self.running_loss = {}
        self.writer = None
        self.name = name
        self.scheduler = scheduler

    def _print_training_status(self):
        if self.writer is None:
            self.writer = SummaryWriter("runs/{}".format(self.name))
            print([k for k in self.running_loss])

        lr = self.scheduler.get_last_lr()[-1]
        metrics_data = [self.running_loss[k] / SUM_FREQ for k in self.running_loss.keys()]
        training_str = "[{:6d}, {:10.7f}] ".format(self.total_steps + 1, lr)
        metrics_str = ("{:10.4f}, " * len(metrics_data)).format(*metrics_data)

        print(training_str + metrics_str)

        for key in self.running_loss:
            val = self.running_loss[key] / SUM_FREQ
            self.writer.add_scalar(key, val, self.total_steps)
            self.running_loss[key] = 0.0

    def push(self, metrics):
        """Add one step's metrics to the running sums, flushing when the window ends."""
        for key in metrics:
            if key not in self.running_loss:
                self.running_loss[key] = 0.0

            self.running_loss[key] += metrics[key]

        if self.total_steps % SUM_FREQ == SUM_FREQ - 1:
            self._print_training_status()
            self.running_loss = {}

        self.total_steps += 1

    def close(self):
        self.writer.close()


class WandbRun:
    """Weights & Biases run; every method is a no-op when `cfg.wandb` is off or wandb is missing."""

    def __init__(self, cfg: TrainConfig):
        self.enabled = cfg.wandb
        self.run = None
        if not self.enabled:
            return
        if not _HAS_WANDB:
            print("[wandb] wandb not installed; pip install wandb to enable logging")
            self.enabled = False
            return
        self.run = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=cfg.name,
            group=cfg.wandb_group,
            tags=cfg.wandb_tags,
            notes=cfg.wandb_notes,
            mode=cfg.wandb_mode,  # online | offline | disabled
            dir=cfg.wandb_dir,
            config=dataclasses.asdict(cfg),
            resume="allow",
            id=cfg.wandb_run_id,
        )

    def watch(self, model: torch.nn.Module, log_freq: int = 1000) -> None:
        if self.run is None:
            return
        wandb.watch(model, log="gradients", log_freq=log_freq, log_graph=False)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if self.run is None:
            return
        wandb.log(metrics, step=step)

    def save_artifact(self, path: str | Path, name: str, artifact_type: str = "model") -> None:
        if self.run is None:
            return
        art = wandb.Artifact(name=name, type=artifact_type)
        art.add_file(str(path))
        wandb.log_artifact(art)

    def finish(self) -> None:
        if self.run is None:
            return
        wandb.finish()
