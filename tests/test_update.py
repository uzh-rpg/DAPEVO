"""The fused update operator and patchifier: init, gate behavior and patch co-location."""

from __future__ import annotations

import pytest
import torch

from dapevo.models.fusion import ContextFusion, CorrGate
from dapevo.models.update import Update
from dapevo.models.vonet import DAPEVONet

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

P = 3
DIM = 384
CORR_W = 2 * 49 * P * P  # 882


# --- helpers ---


def _copy_shared_weights(fused: Update, dpvo: torch.nn.Module) -> None:
    """Load DPVO's operator weights into `Update`; only the gate keys may be missing."""
    shared = {k: v for k, v in dpvo.state_dict().items()}
    missing, unexpected = fused.load_state_dict(shared, strict=False)
    assert not unexpected, f"DPVO keys absent from Update: {unexpected}"
    assert set(missing) == {"gate.fc.weight", "gate.fc.bias"}, missing


def _edges(n_edges: int, device: str):
    """A small edge set with real neighbor structure (several patches, 2 frames)."""
    kk = torch.arange(n_edges, device=device) % (n_edges // 2)
    jj = (torch.arange(n_edges, device=device) // (n_edges // 2)).long()
    ii = torch.zeros_like(jj)
    return ii, jj, kk


def _inputs(n_edges: int, device: str, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    net = torch.randn(1, n_edges, DIM, device=device, generator=g)
    inp = torch.randn(1, n_edges, DIM, device=device, generator=g)
    c_rgb = torch.randn(1, n_edges, CORR_W, device=device, generator=g)
    c_evt = torch.randn(1, n_edges, CORR_W, device=device, generator=g)
    return net, inp, c_rgb, c_evt


# --- fusion primitives ---


def test_fuse_inp_zero_init():
    """ContextFusion is the exact identity on the RGB stream at construction."""
    fuse = ContextFusion(DIM)
    a = torch.randn(4, DIM)
    b = torch.randn(4, DIM)
    assert torch.equal(fuse.mlp(torch.cat([a, b], -1)), torch.zeros(4, DIM))
    assert torch.equal(fuse(a, b), a)


def test_fuse_inp_zero_init_still_trains():
    """The zero init is in the last layer's weight, so gradient still reaches it."""
    fuse = ContextFusion(DIM)
    a, b = torch.randn(4, DIM), torch.randn(4, DIM)
    fuse(a, b).sum().backward()
    assert fuse.mlp[-1].weight.grad.abs().sum() > 0


def test_corr_gate_designed_init():
    """The gate starts at sigmoid(-2) ~ 0.12, one scalar per edge."""
    gate = CorrGate(DIM)
    g = gate(torch.randn(1, 8, DIM), torch.randn(1, 8, DIM))
    assert g.shape == (1, 8, 1), "gate must be scalar per edge, not per channel"
    assert torch.allclose(g, torch.full_like(g, 0.11920292), atol=1e-6)
    assert 0.0 < float(g.min()) < 0.2


# --- operator equivalence ---


@requires_cuda
@pytest.mark.parametrize("g_value, swap", [(0.0, "evt"), (1.0, "rgb")])
def test_gated_off_half_is_inert(g_value, swap):
    """At g=0 the event half cannot affect the output, and at g=1 the RGB half cannot."""
    device = "cuda"
    torch.manual_seed(0)
    op = Update(P).to(device).eval()
    op.gate_override = g_value

    n_edges = 8
    ii, jj, kk = _edges(n_edges, device)
    net, inp, c_rgb, c_evt = _inputs(n_edges, device)
    other = torch.randn_like(c_rgb)
    corr_a = torch.cat([c_rgb, c_evt], -1)
    corr_b = torch.cat([other, c_evt], -1) if swap == "rgb" else torch.cat([c_rgb, other], -1)

    with torch.no_grad():
        n_a, (d_a, w_a, g) = op(net, inp, corr_a, ii, jj, kk)
        n_b, (d_b, w_b, _) = op(net, inp, corr_b, ii, jj, kk)

    assert torch.equal(n_a, n_b), f"the {swap} half leaked at g={g_value}"
    assert torch.equal(d_a, d_b)
    assert torch.equal(w_a, w_b)
    assert float(g.min()) == float(g.max()) == g_value


@requires_cuda
def test_gate_predicted_lies_between_the_two():
    """With the gate predicted, the output is a genuine blend of the two extremes."""
    device = "cuda"
    torch.manual_seed(0)
    fused = Update(P).to(device).eval()
    n_edges = 8
    ii, jj, kk = _edges(n_edges, device)
    net, inp, c_rgb, c_evt = _inputs(n_edges, device)
    corr = torch.cat([c_rgb, c_evt], -1)

    with torch.no_grad():
        fused.gate_override = None
        e_mid, g = fused.fuse_corr(corr)
        fused.gate_override = 0.0
        e_rgb, _ = fused.fuse_corr(corr)
        fused.gate_override = 1.0
        e_evt, _ = fused.fuse_corr(corr)

    expected = (1 - g) * e_rgb + g * e_evt
    assert torch.allclose(e_mid, expected, atol=1e-5)
    # Designed init leans on RGB but is not pinned to it.
    assert not torch.equal(e_mid, e_rgb)
    assert (e_mid - e_rgb).abs().mean() < (e_mid - e_evt).abs().mean()


# --- checkpoint init ---


def test_update_fused_accepts_all_dpvo_keys():
    """The fused operator is DPVO's plus the gate, which the DPVO warm start relies on."""
    from dapevo.models.vonet import UpdateRGB

    _copy_shared_weights(Update(P), UpdateRGB(P))


# --- patch co-location ---


@requires_cuda
def test_both_descriptors_sampled_at_same_coords():
    """RGB and event descriptors are sampled at the same centroids."""
    device = "cuda"
    net = DAPEVONet(event_voxel_bins=5).to(device).eval()
    h, w = 30, 40
    b, n = 1, 2

    class _CoordMap(torch.nn.Module):
        """Stand-in encoder whose output channel 0/1 is the (x, y) of each cell."""

        def __init__(self, channels):
            super().__init__()
            self.channels = channels

        def forward(self, _x):
            ys, xs = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float),
                torch.arange(w, device=device, dtype=torch.float),
                indexing="ij",
            )
            m = torch.zeros(b, n, self.channels, h, w, device=device)
            m[:, :, 0] = xs
            m[:, :, 1] = ys
            return m

    net.patchify_rgb.fnet = _CoordMap(128)
    net.patchify_rgb.inet = _CoordMap(DIM)
    net.patchify_evt.fnet = _CoordMap(128)
    net.patchify_evt.inet = _CoordMap(DIM)

    images = torch.rand(b, n, 3, h * 4, w * 4, device=device)
    voxels = torch.rand(b, n, 5, h * 4, w * 4, device=device)

    with torch.no_grad():
        _, _, gmap_rgb, gmap_evt, _, _ = net.patchify(images, voxels, M=16)

    ctr = P // 2
    assert torch.equal(gmap_rgb[..., ctr, ctr], gmap_evt[..., ctr, ctr]), (
        "RGB and event descriptors came from different image locations"
    )


@requires_cuda
def test_event_branch_inert_when_gated_off():
    """End to end: with g = 0, event data reaches neither the operator nor the trajectory."""
    from dapevo.models.tracker import DAPEVOTracker
    from tests.helpers import build_test_tracker, make_cfg

    device = "cuda"
    H, W, V, M = 128, 160, 5, 32
    n_packets = 8  # enough to reach initialization (n == 8)

    torch.manual_seed(7)
    tex = torch.rand(H, W, device=device)
    K = torch.tensor([80.0, 80.0, W / 2, H / 2], device=device)

    captured: dict = {}

    def _tracker(tag: str):
        torch.manual_seed(1234)  # identical weights per run
        net = DAPEVONet(event_voxel_bins=V).to(device).eval()
        net.update.gate_override = 0.0  # hard RGB-only fusion

        inner = net.update.fuse_corr

        def spy(corr, *args, **kwargs):
            out, g = inner(corr, *args, **kwargs)
            captured.setdefault(tag, []).append(out.detach().clone())
            return out, g

        net.update.fuse_corr = spy

        # patchify_compile stays on, as in the default config.
        cfg = make_cfg(M=M, keyframe_culling="original", patchify_compile=True)
        tr = build_test_tracker(DAPEVOTracker, cfg, net, H, W, ba_iters=(4, 1, 4), thresh_width=W)
        # An untrained operator's motion probe would reject every packet.
        tr.motion_probe = lambda: 999.0
        return tr

    # Two runs with the same events (a control for BA's nondeterminism), one with others.
    ta, ta2, tb = _tracker("a"), _tracker("a2"), _tracker("b")
    runs = ((ta, 1.0), (ta2, 1.0), (tb, 37.0))
    pre_ba_checked = 0

    for t in range(n_packets):
        s = torch.roll(tex, shifts=-3 * t, dims=-1)
        rgb = (s * 255).expand(3, H, W).contiguous()
        for tracker, scale in runs:
            # Same seed per packet in every run, so the random centroids match.
            torch.manual_seed(1000 + t)
            tracker(
                tstamp=float(t),
                rgb_image=rgb,
                voxel=(s * scale).expand(V, H, W).contiguous(),
                intrinsics=K,
            )

        if ta.is_initialized:
            continue  # BA has run; past here only the tolerance check applies

        # Exact, while everything upstream of BA is still deterministic.
        assert torch.equal(ta.imap_, tb.imap_), f"pkt {t}: fused context leaked event data"
        assert torch.equal(ta.gmap_, tb.gmap_), f"pkt {t}: RGB descriptors changed with the voxel"
        assert torch.equal(ta.pg.patches_, tb.pg.patches_), (
            f"pkt {t}: centroids moved with the voxel"
        )
        pre_ba_checked += 1

    # Guard against a vacuous pass.
    assert pre_ba_checked >= 4, "too few pre-BA packets were actually compared"
    assert ta.is_initialized, "tracker never initialized; the update path never ran"
    assert not torch.equal(ta.gmap_evt_, tb.gmap_evt_), (
        "event descriptors identical -- the perturbation never reached the event branch"
    )
    assert captured["a"], "fuse_corr was never called"

    # The operator's correlation input on the first update, before any BA, is identical.
    assert torch.equal(captured["a"][0], captured["b"][0]), (
        "fused correlation differs while the gate was closed: "
        "event information is leaking through the fusion"
    )

    # Past BA, the events may move the trajectory no more than the control run differs.
    import numpy as np

    pa, pa2, pb = ta.terminate()[0], ta2.terminate()[0], tb.terminate()[0]
    assert np.abs(pa[:, :3]).max() > 0, "trajectory is all-identity; nothing was tested"
    control = float(np.abs(pa - pa2).max())
    perturbed = float(np.abs(pa - pb).max())
    tol = max(10 * control, 1e-5)
    assert perturbed <= tol, (
        f"event stream moved the trajectory by {perturbed:.2e} while the gate was "
        f"closed, well above BA's own noise floor of {control:.2e}"
    )


@requires_cuda
def test_random_selector_ignores_voxel_content():
    """`random` placement ignores the event voxel, so events cannot move the centroids."""
    device = "cuda"
    net = DAPEVONet(event_voxel_bins=5).to(device).eval()
    b, n, H, W = 1, 2, 120, 160
    images = torch.rand(b, n, 3, H, W, device=device)
    vox_a = torch.rand(b, n, 5, H, W, device=device)
    vox_b = torch.rand(b, n, 5, H, W, device=device) * 5.0

    def _patches(voxels, seed=1234):
        torch.manual_seed(seed)
        with torch.no_grad():
            return net.patchify(images, voxels, M=16, selector="random")[5]

    assert torch.equal(_patches(vox_a), _patches(vox_b))


@requires_cuda
def test_event_scorer_selector_places_patches_where_the_scorer_is_hot():
    """`event_scorer` puts every patch on a hot block and reaches all four quadrants."""
    device = "cuda"
    net = DAPEVONet(event_voxel_bins=5).to(device).eval()
    b, n, H, W = 1, 2, 120, 160
    h, w = H // 4, W // 4  # score map is (h - 2, w - 2) = (28, 38)
    rows, cols = ((3, 10), (18, 25)), ((4, 12), (24, 32))  # one block per quadrant

    class _HotBlocks(torch.nn.Module):
        """Pre-sigmoid scores: strongly positive on four blocks, negative elsewhere."""

        def forward(self, _voxels):
            s = torch.full((b, n, h - 2, w - 2), -20.0, device=device)
            for r0, r1 in rows:
                for c0, c1 in cols:
                    s[:, :, r0:r1, c0:c1] = 20.0
            return s

    net.patchify_evt.scorer = _HotBlocks()

    images = torch.rand(b, n, 3, H, W, device=device)
    voxels = torch.rand(b, n, 5, H, W, device=device)
    torch.manual_seed(0)
    with torch.no_grad():
        patches = net.patchify(images, voxels, M=16, selector="event_scorer")[5]

    # Feature-map coords are score-map coords + 1; the sampler's pooling windows
    # can land a pixel or two past a block edge, which the tolerance allows.
    xs = patches[..., 0, P // 2, P // 2].flatten().tolist()
    ys = patches[..., 1, P // 2, P // 2].flatten().tolist()
    tol = 2

    def block(v, spans):
        hits = [k for k, (a, c) in enumerate(spans) if a + 1 - tol <= v < c + 1 + tol]
        return hits[0] if hits else None

    seen = set()
    for x, y in zip(xs, ys):
        bx, by = block(x, cols), block(y, rows)
        assert bx is not None and by is not None, f"patch at ({x}, {y}) is off the hot blocks"
        seen.add((by, bx))
    assert seen == {(0, 0), (0, 1), (1, 0), (1, 1)}, f"quadrants reached: {sorted(seen)}"


# --- `gate_override`: the constant-gate ablation, from config to operator ---


def test_gate_override_reaches_the_operator():
    assert Update(P).gate_override is None
    assert Update(P, gate_override=0.5).gate_override == 0.5
    # A Python float, since `fuse_corr` passes it to `full_like`.
    assert isinstance(Update(P, gate_override=0).gate_override, float)


def test_gate_override_survives_the_vonet_and_config_plumbing():
    from dapevo.config import DAPEVOConfig
    from dapevo.evaluation.cli import _OVERRIDE_FIELDS

    # `_OVERRIDE_FIELDS` is what copies the flag onto the config.
    assert "gate_override" in _OVERRIDE_FIELDS
    assert DAPEVOConfig().gate_override is None

    net = DAPEVONet(gate_override=0.5)
    assert net.update.gate_override == 0.5


@requires_cuda
def test_gate_override_half_is_a_real_blend_not_either_endpoint():
    """g = 0.5 must land strictly between the RGB-only and event-only embeddings."""
    device = "cuda"
    torch.manual_seed(0)
    fused = Update(P, gate_override=0.5).to(device).eval()
    n_edges = 8
    _edges(n_edges, device)
    net, inp, c_rgb, c_evt = _inputs(n_edges, device)
    corr = torch.cat([c_rgb, c_evt], -1)

    with torch.no_grad():
        e_half, g = fused.fuse_corr(corr)
        fused.gate_override = 0.0
        e_rgb, _ = fused.fuse_corr(corr)
        fused.gate_override = 1.0
        e_evt, _ = fused.fuse_corr(corr)

    assert torch.equal(g, torch.full_like(g, 0.5))
    assert torch.allclose(e_half, 0.5 * (e_rgb + e_evt), atol=1e-5)
    # Unlike the learned gate at init (g ~ 0.12), it is far from the RGB-only embedding.
    assert not torch.allclose(e_half, e_rgb, atol=1e-3)
