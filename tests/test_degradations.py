"""Modality degradations (CPU-only): the same seed gives the same output, and degrading
one modality leaves the other untouched.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from dapevo.stream import degradations as degr  # noqa: E402


def _clip(seed=0):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.rand(1, 5, 3, 32, 48, generator=g) * 255.0
    vox = torch.rand(1, 5, 5, 32, 48, generator=g)
    return imgs, vox


# --- training curriculum ---


def test_training_rgb_degrade_leaves_events_clean():
    imgs, vox = _clip()
    rng = np.random.RandomState(0)
    cfg = degr.DegradationConfig(rgb_degrade_prob=1.0, event_degrade_prob=0.0)
    i2, v2, tag = degr.apply_training_degradation(imgs.clone(), vox.clone(), "joint", rng, cfg)
    assert i2.shape == imgs.shape and v2.shape == vox.shape
    assert torch.equal(v2, vox), "events must stay clean when RGB is degraded"
    assert not torch.equal(i2, imgs), "RGB must change"
    assert tag.startswith("rgb:")


def test_training_event_degrade_leaves_rgb_clean():
    imgs, vox = _clip()
    rng = np.random.RandomState(1)
    cfg = degr.DegradationConfig(rgb_degrade_prob=0.0, event_degrade_prob=1.0)
    i2, v2, tag = degr.apply_training_degradation(imgs.clone(), vox.clone(), "joint", rng, cfg)
    assert torch.equal(i2, imgs), "RGB must stay clean when events are degraded"
    assert not torch.equal(v2, vox), "events must change"
    assert tag.startswith("evt:")


def test_training_non_joint_untouched():
    imgs, vox = _clip()
    rng = np.random.RandomState(2)
    cfg = degr.DegradationConfig(rgb_degrade_prob=1.0, event_degrade_prob=1.0)
    for mode in ("event_only", "rgb_only"):
        i2, v2, tag = degr.apply_training_degradation(imgs.clone(), vox.clone(), mode, rng, cfg)
        assert torch.equal(i2, imgs) and torch.equal(v2, vox) and tag == ""


def test_training_zero_prob_is_noop():
    imgs, vox = _clip()
    rng = np.random.RandomState(3)
    i2, v2, tag = degr.apply_training_degradation(
        imgs.clone(), vox.clone(), "joint", rng, degr.DegradationConfig()
    )
    assert torch.equal(i2, imgs) and torch.equal(v2, vox) and tag == ""


# --- hard scenarios ---


@pytest.mark.parametrize("scenario", degr.SCENARIOS)
def test_hard_scenario_deterministic_and_shape(scenario):
    frames = (torch.rand(6, 3, 32, 48) * 255).to(torch.uint8)
    voxels = torch.rand(6, 5, 32, 48)
    a_f, a_v = degr.apply_hard_scenario(frames, voxels, scenario, "env/Easy/P001", base_seed=1234)
    b_f, b_v = degr.apply_hard_scenario(frames, voxels, scenario, "env/Easy/P001", base_seed=1234)
    assert a_f.shape == frames.shape and a_v.shape == voxels.shape
    assert a_f.dtype == torch.uint8, "RGB dtype must be preserved"
    assert torch.equal(a_f, b_f) and torch.equal(a_v, b_v), "must be reproducible"


def test_hard_clean_is_identity():
    frames = (torch.rand(4, 3, 16, 16) * 255).to(torch.uint8)
    voxels = torch.rand(4, 5, 16, 16)
    f, v = degr.apply_hard_scenario(frames, voxels, "clean", "s", base_seed=7)
    assert torch.equal(f, frames) and torch.equal(v, voxels)


def test_hard_dark_rgb_actually_darkens_and_keeps_events():
    frames = torch.full((4, 3, 16, 16), 200.0).to(torch.uint8)
    voxels = torch.rand(4, 5, 16, 16)
    f, v = degr.apply_hard_scenario(frames, voxels, "dark_rgb", "s", base_seed=7)
    assert f.float().mean() < frames.float().mean(), "dark_rgb should reduce brightness"
    assert torch.equal(v, voxels), "RGB scenario must leave events untouched"


def test_hard_dead_events_zeros_a_contiguous_run():
    frames = (torch.rand(8, 3, 16, 16) * 255).to(torch.uint8)
    voxels = torch.ones(8, 5, 16, 16)
    f, v = degr.apply_hard_scenario(frames, voxels, "dead_events", "s", base_seed=7)
    per_frame_sum = v.flatten(1).sum(dim=1)
    n_dead = int((per_frame_sum == 0).sum())
    assert n_dead > 0, "some event frames must be zeroed"
    assert torch.equal(f, frames), "event scenario must leave RGB untouched"


def test_hard_different_sequence_differs():
    frames = (torch.rand(5, 3, 16, 16) * 255).to(torch.uint8)
    voxels = torch.rand(5, 5, 16, 16)
    a_f, _ = degr.apply_hard_scenario(frames, voxels, "dark_rgb", "seqA", base_seed=1)
    b_f, _ = degr.apply_hard_scenario(frames, voxels, "dark_rgb", "seqB", base_seed=1)
    assert not torch.equal(a_f, b_f), "different sequences should get different corruption"


def test_stable_hash_is_process_independent():
    """The per-sequence degradation seed is pinned and independent of PYTHONHASHSEED."""
    import os
    import subprocess

    assert degr.stable_hash("abandonedfactory/Easy/P011") == 3277064192344984700
    assert degr.stable_hash("a") != degr.stable_hash("b")
    code = "from dapevo.stream import degradations as d; print(d.stable_hash('abandonedfactory/Easy/P011'))"
    for seed in ("0", "12345"):
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
        )
        assert out.stdout.strip() == "3277064192344984700"
