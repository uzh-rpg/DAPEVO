"""DataLoader construction for training: `make_loader`, with seeded workers."""

from __future__ import annotations

import functools
import os
import random
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from dapevo.training.config import TrainConfig


def _worker_init_fn(worker_id: int, base_seed: int) -> None:
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)
    torch.manual_seed(base_seed + worker_id)


def make_loader(
    dataset,
    cfg: TrainConfig,
    *,
    train: bool,
    batch_size: int = 1,
) -> DataLoader:
    """Build the training or validation DataLoader for `dataset`.

    Validation uses `val_num_workers` workers, by default `min(2, num_workers)`.
    """
    if train:
        num_workers = cfg.num_workers
    elif cfg.val_num_workers is not None:
        num_workers = cfg.val_num_workers
    else:
        num_workers = min(2, cfg.num_workers)

    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=bool(train),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=bool(train),
    )
    if num_workers > 0:
        # Random-scale augmentation fragments the glibc heap, so worker memory keeps
        # growing; trimming on every free keeps it flat. A value already set wins.
        os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "0")
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = cfg.persistent_workers
        kwargs["prefetch_factor"] = cfg.prefetch_factor
        kwargs["worker_init_fn"] = functools.partial(_worker_init_fn, base_seed=cfg.seed)
    return DataLoader(dataset, **kwargs)
