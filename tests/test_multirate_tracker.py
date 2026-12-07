"""Event-only packets on the fused tracker: gate clamping, the RGB-less context, edge
masks, culling bookkeeping and `init_requires_joint`.

`fastba.BA` is nondeterministic, so tracker checks stop before it or compare bookkeeping.
"""

import numpy as np
import pytest
import torch

from dapevo.models.fusion import clamp_gate, gate_mean
from dapevo.stream.packet_plan import keeps_rgb

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, W, V, M = 128, 160, 5, 32


# --- clamp_gate ---


def test_clamp_gate_forces_events_where_rgb_is_invalid():
    g = torch.rand(1, 8, 1)
    rgb_valid = torch.tensor([1, 1, 0, 0, 1, 0, 1, 0], dtype=torch.bool)
    out, free = clamp_gate(g.clone(), rgb_valid)

    assert torch.equal(out[0, ~rgb_valid, 0], torch.ones(4)), "clamped edges are not 1"
    assert torch.equal(out[0, rgb_valid, 0], g[0, rgb_valid, 0]), "free edges were touched"
    # The reported mean describes the prediction, not the clamp.
    assert torch.allclose(gate_mean(out, free), g[0, rgb_valid, 0].mean())


def test_clamp_gate_is_a_noop_without_masks():
    g = torch.rand(1, 8, 1)
    out, free = clamp_gate(g.clone())
    assert torch.equal(out, g) and free is None
    assert torch.allclose(gate_mean(out, free), g.mean())


def test_clamp_gate_forces_rgb_where_events_are_invalid():
    g = torch.rand(1, 6, 1)
    evt_valid = torch.tensor([1, 0, 1, 0, 1, 1], dtype=torch.bool)
    out, _ = clamp_gate(g.clone(), None, evt_valid)
    assert torch.equal(out[0, ~evt_valid, 0], torch.zeros(2))


def test_full_clamp_equals_gate_override_one():
    """An all-False `rgb_valid` gives bit-identical outputs to `gate_override = 1.0`."""
    from dapevo.models.update import Update

    device = "cuda"
    torch.manual_seed(0)
    op = Update(3).to(device).eval()

    E, D = M, 384
    torch.manual_seed(1)
    net = torch.randn(1, E, D, device=device)
    inp = torch.randn(1, E, D, device=device)
    corr = torch.randn(1, E, 2 * op.corr_width, device=device)
    ii = torch.zeros(E, dtype=torch.long, device=device)
    jj = torch.ones(E, dtype=torch.long, device=device)
    kk = torch.arange(E, dtype=torch.long, device=device)
    invalid = torch.zeros(E, dtype=torch.bool, device=device)

    with torch.no_grad():
        _, (d_mask, w_mask, g_mask) = op(net, inp, corr, ii, jj, kk, rgb_valid=invalid)
        op.gate_override = 1.0
        _, (d_ovr, w_ovr, g_ovr) = op(net, inp, corr, ii, jj, kk)

    assert torch.equal(g_mask, g_ovr), "clamped gate differs from the forced gate"
    assert torch.equal(d_mask, d_ovr), "delta differs under a fully-clamped gate"
    assert torch.equal(w_mask, w_ovr), "weight differs under a fully-clamped gate"


# --- context path ---


def _net():
    from dapevo.models.vonet import DAPEVONet

    torch.manual_seed(1234)
    return DAPEVONet(event_voxel_bins=V).cuda().eval()


def test_absent_rgb_context_differs_from_the_fused_one():
    """The RGB-less fallback changes the context."""
    net = _net()
    n = 3
    img = torch.rand(1, n, 3, H, W, device="cuda")
    vox = torch.randn(1, n, V, H, W, device="cuda")

    with torch.no_grad():
        torch.manual_seed(0)
        *_, imap_joint, _ = net.patchify(img, vox, M)
        torch.manual_seed(0)
        *_, imap_absent, _ = net.patchify(None, vox, M)

    assert not torch.equal(imap_joint, imap_absent), (
        "absent-RGB context identical to the joint one -- the fallback never fired"
    )


def test_skipped_rgb_returns_no_pyramid_and_zero_descriptors():
    net = _net()
    vox = torch.randn(1, 2, V, H, W, device="cuda")
    with torch.no_grad():
        fmap_rgb, fmap_evt, gmap_rgb, gmap_evt, _, _ = net.patchify(None, vox, M)

    assert fmap_rgb is None, "an RGB pyramid was built for a packet with no RGB"
    assert torch.count_nonzero(gmap_rgb) == 0, "RGB descriptors are not zeroed"
    assert torch.count_nonzero(gmap_evt) > 0, "event descriptors are empty"


# --- tracker ---


def _tracker(evt_thresh=None, init_requires_joint=False):
    from tests.helpers import make_tracker

    return make_tracker(
        M=M,
        ht=H,
        wd=W,
        bins=V,
        keyframe_culling="original",
        keyframe_thresh_evt_only=evt_thresh,
        init_requires_joint=init_requires_joint,
    )


def _drive(tr, n_packets=16, stride=1, phase=0, no_rgb=()):
    """Feed `tr` a packet stream: RGB on the `rgb_stride` schedule, minus `no_rgb`."""
    torch.manual_seed(7)
    tex = torch.rand(H, W, device="cuda")
    K = torch.tensor([80.0, 80.0, W / 2, H / 2], device="cuda")
    for t in range(n_packets):
        s = torch.roll(tex, shifts=-3 * t, dims=-1)
        torch.manual_seed(1000 + t)
        rgb = (
            (s * 255).expand(3, H, W).contiguous()
            if keeps_rgb(t, stride, phase) and t not in no_rgb
            else None
        )
        tr(float(t), rgb, s.expand(V, H, W).contiguous(), K)
    return tr


def test_any_mix_of_joint_and_event_only_packets_is_tracked():
    """Event-only packets at arbitrary positions, on no stride schedule, are tracked."""
    no_rgb = {3, 13, 14, 27, 35}
    tr = _drive(_tracker(init_requires_joint=True), n_packets=40, no_rgb=no_rgb)
    assert tr.is_initialized and tr._rgb_missing_seen
    poses, tstamps = tr.terminate()
    # Packet 3 comes before initialization and is held back (`init_requires_joint`);
    # every later packet, joint or event-only, gets a pose.
    assert tstamps.tolist() == [float(t) for t in range(40) if t != 3]
    assert np.isfinite(poses).all()


def test_edge_mask_needs_rgb_at_both_endpoints():
    tr = _tracker()
    tr._rgb_missing_seen = True
    tr.n = 4
    tr.set_frame_modality(
        slice(0, 4), has_rgb=torch.tensor([True, False, True, True], device="cuda")
    )
    # Patch 0 lives on frame 0 (RGB), patch M on frame 1 (no RGB).
    kk = torch.tensor([0, 0, M, M], device="cuda")
    jj = torch.tensor([2, 1, 2, 1], device="cuda")  # target: RGB, none, RGB, none
    tr.ix[: 2 * M] = torch.arange(2, device="cuda").repeat_interleave(M)

    mask = tr._modality_edge_mask(kk, jj)
    assert mask.tolist() == [True, False, False, False], (
        "an edge is RGB-valid only when BOTH endpoints carried RGB"
    )


def test_edge_mask_is_none_on_synchronized_runs():
    tr = _drive(_tracker())
    assert tr._rgb_missing_seen is False, "a stride-1 run never sees an RGB-less packet"
    assert tr._modality_edge_mask(tr.pg.kk, tr.pg.jj) is None, (
        "a synchronized run must stay off the masked code path entirely"
    )


def test_multirate_run_has_a_strict_subset_of_rgb_edges():
    tr = _drive(_tracker(), n_packets=24, stride=4)
    assert tr._rgb_missing_seen is True
    mask = tr._modality_edge_mask(tr.pg.kk, tr.pg.jj)
    frac = float(mask.float().mean())
    assert 0.0 < frac < 1.0, f"RGB-valid edge fraction {frac} is degenerate"


def test_has_rgb_survives_keyframe_culling():
    """Culling renumbers every per-frame buffer; `has_rgb_` must move with them."""
    tr = _drive(_tracker(), n_packets=24, stride=3)
    assert tr._n_culled > 0, "nothing was ever culled; this test would pass vacuously"
    # The surviving RGB count and fraction stay in range.
    assert int(tr.has_rgb_[: tr.n].sum()) <= tr.n
    assert 0 <= tr.retained_rgb_fraction <= 1.0


def test_modality_flag_mirrors_stay_in_sync_through_culling():
    """The host mirrors `has_rgb_cpu` / `has_evt_cpu` match the device flags after culling."""
    tr = _drive(_tracker(), n_packets=24, stride=3)
    assert tr._n_culled > 0, "nothing was ever culled"
    assert tr.has_rgb_[: tr.n].tolist() == tr.has_rgb_cpu[: tr.n].tolist()
    assert tr.has_evt_[: tr.n].tolist() == tr.has_evt_cpu[: tr.n].tolist()


# --- rgb_phase ---


def _rgb_pattern(stride, phase, n_packets=24):
    """Which packets carried RGB, by packet index, for one (stride, phase)."""
    tr = _drive(_tracker(), n_packets=n_packets, stride=stride, phase=phase)
    return tr.has_rgb_[: tr.n].tolist()


def test_rgb_phase_zero_reproduces_the_unphased_pattern():
    """Phase 0 is repeatable, and the phase wraps modulo the stride."""
    assert _rgb_pattern(3, 0) == _rgb_pattern(3, 0)
    assert _rgb_pattern(3, 0) == _rgb_pattern(3, 3), (
        "phase must wrap: 3 and 0 are the same schedule at stride 3"
    )


def test_rgb_phase_shifts_which_packets_carry_rgb():
    patterns = [_rgb_pattern(3, p) for p in range(3)]
    assert len({tuple(p) for p in patterns}) > 1, "phase did not move the RGB pattern"


def test_rgb_phase_is_inert_at_stride_one():
    tr = _drive(_tracker(), stride=1, phase=2)
    assert tr._rgb_missing_seen is False, (
        "a stride-1 run never sees an RGB-less packet, at any phase"
    )
    assert all(tr.has_rgb_[: tr.n].tolist()), "stride 1 must keep RGB on every frame"


# --- cull telemetry ---


def test_cull_stats_are_recorded_on_synchronized_runs():
    """Cull counts are also kept at stride 1, where `retained_rgb_fraction` is 1."""
    tr = _drive(_tracker(), n_packets=24)
    stats = tr.cull_stats
    assert stats["kept_total"] > 0
    assert stats["kept_total"] == tr.n, "kept_total disagrees with the live frame count"
    assert stats["retained_rgb_fraction"] == 1.0, "every stride-1 frame carries RGB"
    # Every accepted packet added a frame, and every cull removed one.
    assert stats["n_culled"] == tr.counter - tr.n


def test_cull_threshold_only_raised_for_rgb_less_candidates():
    tr = _tracker(evt_thresh=50.0)
    tr.n = 3
    tr.set_frame_modality(slice(0, 3), has_rgb=torch.tensor([True, False, True], device="cuda"))
    assert tr._cull_threshold(0) == tr.keyframe_thresh
    assert tr._cull_threshold(1) == 50.0
    assert tr._cull_threshold(2) == tr.keyframe_thresh


def test_cull_threshold_key_is_inert_when_unset():
    tr = _tracker(evt_thresh=None)
    tr.n = 2
    tr.set_frame_modality(slice(0, 2), has_rgb=torch.tensor([True, False], device="cuda"))
    assert tr._cull_threshold(0) == tr.keyframe_thresh
    assert tr._cull_threshold(1) == tr.keyframe_thresh


def test_evt_threshold_raises_the_retained_rgb_fraction():
    """Raising `keyframe_thresh_evt_only` does not lower the retained RGB fraction."""
    base = _drive(_tracker(evt_thresh=None), n_packets=32, stride=4)
    lifted = _drive(_tracker(evt_thresh=50.0), n_packets=32, stride=4)
    assert lifted.retained_rgb_fraction >= base.retained_rgb_fraction, (
        f"raising the event-only threshold lowered the retained-RGB fraction "
        f"({base.retained_rgb_fraction:.3f} -> {lifted.retained_rgb_fraction:.3f})"
    )


def test_synchronized_run_ignores_keyframe_thresh_evt_only():
    """At `rgb_stride=1`, `keyframe_thresh_evt_only` has no effect (checked before BA runs)."""
    a, b = _tracker(evt_thresh=None), _tracker(evt_thresh=50.0)
    torch.manual_seed(7)
    tex = torch.rand(H, W, device="cuda")
    K = torch.tensor([80.0, 80.0, W / 2, H / 2], device="cuda")

    checked = 0
    for t in range(8):
        s = torch.roll(tex, shifts=-3 * t, dims=-1)
        rgb = (s * 255).expand(3, H, W).contiguous()
        vox = s.expand(V, H, W).contiguous()
        for tr in (a, b):
            torch.manual_seed(1000 + t)
            tr(float(t), rgb, vox, K)
        if a.is_initialized:
            break
        assert torch.equal(a.imap_, b.imap_), f"pkt {t}: context differs"
        assert torch.equal(a.gmap_, b.gmap_), f"pkt {t}: RGB descriptors differ"
        assert torch.equal(a.pg.patches_, b.pg.patches_), f"pkt {t}: patches differ"
        checked += 1

    assert checked >= 4, "too few packets compared before BA"


# --- init_requires_joint ---


def test_init_requires_joint_defers_rgb_less_packets_until_initialized():
    tr = _drive(_tracker(init_requires_joint=True), n_packets=24, stride=3)
    assert tr.is_initialized, "waiting for joint frames never initialized at all"
    # 8 joint keyframes at stride 3 take >= 24 packets; the RGB-less 2 in 3 are declined.
    # A declined packet is never counted.
    deferred = 24 - tr.counter
    assert deferred >= 14, f"only {deferred} packets deferred"
    # After init, RGB-less frames are tracked normally.
    assert not bool(tr.has_rgb_[: tr.n].all()), "RGB-less frames never entered the graph"


def test_init_requires_joint_declines_without_emitting_a_pose():
    """A declined packet is absent from the trajectory, not emitted as an identity pose."""
    tr = _drive(_tracker(init_requires_joint=True), n_packets=24, stride=3)
    poses, tstamps = tr.terminate()
    assert len(tstamps) == tr.counter < 24, "declined packets still produced poses"
    assert float(tstamps[0]) == 0.0, "stride 3 phase 0: packet 0 is joint and must be kept"


def test_init_requires_joint_is_inert_when_synchronized():
    a = _drive(_tracker(init_requires_joint=True), n_packets=16)
    assert a.counter == 16, "a stride-1 run has nothing to defer"
    assert a.n == _drive(_tracker(), n_packets=16).n


def test_init_requires_joint_cannot_stall_an_event_only_run():
    """With `drop_modality: rgb` no packet can be joint, so nothing is deferred."""
    tr = _tracker(init_requires_joint=True)
    tr.drop_modality = "rgb"
    tr = _drive(tr, n_packets=16, stride=3)
    assert tr.counter == 16, "deferred packets a config can never supply"
    assert tr.is_initialized
