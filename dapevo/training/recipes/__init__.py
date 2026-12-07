"""Training recipes, selected by the `recipe:` key of a train config.

A recipe is a `run(cfg)` function that owns one full training loop:
  - `event`: stage 1, the event patchifier and scorer against a frozen DPVO operator.
  - `fusion`: stage 2, the fusion weights, then the update operator at a lower LR.
"""

from __future__ import annotations

from typing import Callable, Dict

from . import event, fusion

RECIPES: Dict[str, Callable[..., None]] = {
    "event": event.run,
    "fusion": fusion.run,
}

__all__ = ["RECIPES"]
