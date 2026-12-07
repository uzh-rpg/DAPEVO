"""`skip_empty_event_voxels`: an empty event window is never patchified.

An event-only packet is skipped; a joint packet keeps its RGB and clears `has_evt`.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, W, V, M = 128, 160, 5, 32


def _tracker(*, frac=0.0, min_event_frac=0.0):
    from tests.helpers import make_tracker

    # `frac=0` disables the init guard, which would otherwise reject an empty first packet.
    return make_tracker(
        M=M,
        ht=H,
        wd=W,
        bins=V,
        min_event_frac=min_event_frac,
        skip_empty_event_voxels=True,
        init_min_event_frac=frac,
    )


def _packet(tr, *, nonzero_frac, rgb=True, t=0.0):
    vox = torch.zeros(V, H, W, device="cuda")
    k = int(round(nonzero_frac * vox.numel()))
    if k:
        vox.view(-1)[torch.randperm(vox.numel(), device="cuda")[:k]] = 1.0
    img = torch.randint(0, 255, (3, H, W), dtype=torch.uint8, device="cuda").float()
    K = torch.tensor([80.0, 80.0, W / 2, H / 2], device="cuda")
    tr(t, img if rgb else None, vox, K)


def test_empty_voxel_with_no_rgb_is_skipped():
    tr = _tracker()
    _packet(tr, nonzero_frac=0.0, rgb=False, t=0.0)
    assert tr.n == 0, "an all-zero voxel was patchified into M patches"
    assert tr.counter == 1, "the skipped packet was not recorded"


def test_skipped_packet_still_gets_a_pose():
    """A skipped packet is still recorded, as an identity step from the previous pose."""
    tr = _tracker()
    _packet(tr, nonzero_frac=0.0, rgb=False, t=7.0)
    assert tr.counter == 1 and tr.tlist == [7.0]
    assert tr.n == 0


def test_one_event_is_enough():
    """By default the test is emptiness, not sparsity: a single event is enough."""
    tr = _tracker()
    vox = torch.zeros(V, H, W, device="cuda")
    vox.view(-1)[0] = 1.0
    img = torch.randint(0, 255, (3, H, W), dtype=torch.uint8, device="cuda").float()
    tr(0.0, img, vox, torch.tensor([80.0, 80.0, W / 2, H / 2], device="cuda"))
    assert tr.n == 1


def test_min_event_frac_makes_it_a_sparsity_test():
    tr = _tracker(min_event_frac=0.05)
    _packet(tr, nonzero_frac=0.01, rgb=False, t=0.0)
    assert tr.n == 0 and tr.counter == 1


def test_joint_packet_is_never_skipped():
    """A joint packet with an empty voxel is kept: RGB still carries the frame."""
    tr = _tracker()
    _packet(tr, nonzero_frac=0.0, t=0.0)
    assert tr.n == 1


def test_fused_records_absence_instead_of_skipping():
    """The packet is kept with `has_evt` false, which clamps the gate to RGB."""
    tr = _tracker()
    _packet(tr, nonzero_frac=0.1, rgb=True, t=0.0)  # both modalities
    _packet(tr, nonzero_frac=0.0, rgb=True, t=1.0)  # RGB only
    assert tr.n == 2
    assert bool(tr.has_evt_[0]) is True
    assert bool(tr.has_evt_[1]) is False
    assert tr._empty_evt_seen is True


def test_no_dropout_run_keeps_the_masks_none():
    """With no empty window the modality edge masks stay None."""
    tr = _tracker()
    for i in range(3):
        _packet(tr, nonzero_frac=0.1, rgb=True, t=float(i))
    assert tr._empty_evt_seen is False
    kk = torch.arange(tr.M, device="cuda")
    jj = torch.zeros_like(kk)
    assert tr._modality_edge_mask_evt(kk, jj) is None
