"""`init_min_event_frac`: an event-only tracker does not initialize on a near-empty voxel.

The guard applies only while RGB is unusable, and only before init.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, W, V, M = 128, 160, 5, 32
FRAC = 0.02


def _tracker(*, frac=FRAC, drop_modality=None, skip_empty=True):
    from tests.helpers import make_tracker

    # `init_requires_joint` would decline RGB-less packets before this guard is reached.
    return make_tracker(
        M=M,
        ht=H,
        wd=W,
        bins=V,
        init_min_event_frac=frac,
        drop_modality=drop_modality,
        init_requires_joint=False,
        skip_empty_event_voxels=skip_empty,
    )


def _packet(tr, *, nonzero_frac, rgb=True, t=0.0):
    """Feed one packet whose voxel has exactly `nonzero_frac` non-zero cells."""
    vox = torch.zeros(V, H, W, device="cuda")
    n_cells = vox.numel()
    k = int(round(nonzero_frac * n_cells))
    if k:
        vox.view(-1)[torch.randperm(n_cells, device="cuda")[:k]] = 1.0
    img = torch.randint(0, 255, (3, H, W), dtype=torch.uint8, device="cuda").float()
    K = torch.tensor([80.0, 80.0, W / 2, H / 2], device="cuda")
    tr(t, img if rgb else None, vox, K)


# --- event-only packets ---


def test_sparse_opening_is_skipped_event_only():
    """Below the fraction, an event-only tracker refuses to start."""
    tr = _tracker()
    for i in range(4):
        _packet(tr, nonzero_frac=FRAC / 4, rgb=False, t=float(i))
    assert tr.n == 0, "guard let a near-empty voxel initialize the map"
    # Nothing was recorded: a skipped packet must not appear in the trajectory.
    assert tr.counter == 0 and not tr.tlist


def test_dense_packet_starts_and_guard_then_stops_applying():
    """It gates initialization only: once running, sparse packets are accepted."""
    tr = _tracker()
    _packet(tr, nonzero_frac=FRAC / 4, rgb=False, t=0.0)  # skipped
    _packet(tr, nonzero_frac=10 * FRAC, rgb=False, t=1.0)  # starts the map
    assert tr.n == 1 and tr.counter == 1, "the skipped packet left a trace"
    _packet(tr, nonzero_frac=FRAC / 4, rgb=False, t=2.0)  # n > 0 now: not skipped
    assert tr.n == 2, "guard fired after initialization; it is an n==0 check"


def test_zero_frac_disables_the_guard():
    # The empty-voxel guard is a different rule and would answer first here.
    tr = _tracker(frac=0.0, skip_empty=False)
    _packet(tr, nonzero_frac=0.0, rgb=False, t=0.0)
    assert tr.n == 1


# --- packets with RGB ---


def test_rgb_carries_the_packet_however_sparse_the_events():
    """With RGB present the guard never fires, however few events arrived."""
    tr = _tracker()
    _packet(tr, nonzero_frac=FRAC / 10, rgb=True, t=0.0)
    assert tr.n == 1


def test_fused_drop_rgb_makes_the_packet_event_only():
    """`drop_modality: rgb` is event-only inference, so the guard applies."""
    tr = _tracker(drop_modality="rgb")
    _packet(tr, nonzero_frac=FRAC / 10, rgb=True, t=0.0)
    assert tr.n == 0 and tr.counter == 0


def test_rgb_usable_matrix():
    """`_rgb_usable` is the whole modality rule; pin it directly."""
    assert _tracker()._rgb_usable(True) is True
    assert _tracker()._rgb_usable(False) is False
    # `drop_modality: rgb` is event-only inference, whatever the packet carried.
    assert _tracker(drop_modality="rgb")._rgb_usable(True) is False
