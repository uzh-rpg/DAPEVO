"""The RGB-only baseline (`arch: dpvo`): shared operator body, no event work."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, W, V, M, P = 128, 160, 5, 32, 3


def _dpvo_ckpt() -> Path:
    """The checkpoint named in `configs/model/dpvo.yaml`; the loader test skips if absent."""
    import yaml

    repo = Path(__file__).resolve().parents[1]
    d = yaml.safe_load((repo / "configs/model/dpvo.yaml").read_text())
    p = Path(d["checkpoint"])
    return p if p.is_absolute() else repo / p


DPVO_CKPT = _dpvo_ckpt()


def _tracker(**overrides):
    """A `DPVOTracker` on an untrained `DPVONet`, ready to be fed packets."""
    from dapevo.models.tracker import DPVOTracker
    from dapevo.models.vonet import DPVONet
    from tests.helpers import build_test_tracker, make_cfg

    torch.manual_seed(1234)
    net = DPVONet().cuda().eval()
    tr = build_test_tracker(DPVOTracker, make_cfg(M=M, **overrides), net, H, W)
    # An untrained operator's motion probe would reject every packet.
    tr.motion_probe = lambda: 999.0
    return tr


def _packet(tr, t: float, *, voxel=True):
    img = torch.randint(0, 255, (3, H, W), dtype=torch.uint8, device="cuda").float()
    vox = torch.rand(V, H, W, device="cuda") if voxel else None
    K = torch.tensor([80.0, 80.0, W / 2, H / 2], device="cuda")
    tr(t, img, vox, K)


# --- the operator ---


def _matched_pair():
    """A fused and an RGB-only operator carrying identical weights."""
    from dapevo.models.update import Update
    from dapevo.models.vonet import UpdateRGB

    torch.manual_seed(0)
    fused = Update(P, gate_override=0.0).cuda().eval()
    rgb = UpdateRGB(P).cuda().eval()
    # `strict=True` asserts that the two key sets differ only by the gate.
    rgb.load_state_dict(
        {k: v for k, v in fused.state_dict().items() if not k.startswith("gate.")}, strict=True
    )
    return fused, rgb


def test_update_body_is_shared():
    """Given the same correlation embedding, both operators give bit-identical outputs."""
    from dapevo.models.layout import AggLayout

    fused, rgb = _matched_pair()
    E, D = 512, fused.dim
    net = torch.randn(1, E, D, device="cuda")
    ctx = torch.randn(1, E, D, device="cuda")
    emb = torch.randn(1, E, D, device="cuda")
    ii = torch.randint(0, 8, (E,), device="cuda")
    jj = torch.randint(0, 8, (E,), device="cuda")
    kk = torch.randint(0, M * 8, (E,), device="cuda")
    layout = AggLayout.build(ii, jj, kk)

    stub = lambda corr, rgb_valid=None, evt_valid=None: (emb, None)  # noqa: E731
    fused.fuse_corr, rgb.fuse_corr = stub, stub

    with torch.no_grad():
        n_f, (d_f, w_f, _) = fused(net, ctx, None, ii, jj, kk, layout=layout)
        n_r, (d_r, w_r, _) = rgb(net, ctx, None, ii, jj, kk, layout=layout)

    assert torch.equal(n_f, n_r), "hidden state diverged: the operator body is not shared"
    assert torch.equal(d_f, d_r) and torch.equal(w_f, w_r)


def test_rgb_encode_is_the_gate_zero_limit():
    """`UpdateRGB.fuse_corr` equals `Update.fuse_corr` at `g == 0` on the same input view.

    A contiguous copy matches only to fp32 epsilon: `nn.Linear` uses another cuBLAS kernel.
    """
    fused, rgb = _matched_pair()
    E, half = 512, fused.corr_width
    c_rgb = torch.randn(1, E, half, device="cuda")
    # The event half is arbitrary: at g == 0 it must not reach the output.
    c_evt = torch.randn(1, E, half, device="cuda")
    cat = torch.cat([c_rgb, c_evt], dim=-1)
    view, _ = cat.split(half, dim=-1)
    assert not view.is_contiguous()

    with torch.no_grad():
        e_f, g_f = fused.fuse_corr(cat)
        e_view, g_r = rgb.fuse_corr(view)
        e_contig, _ = rgb.fuse_corr(c_rgb)

    assert torch.equal(e_f, e_view), "the RGB encode is not the g==0 limit"
    assert float(g_f.max()) == 0.0 and g_r is None
    rel = float((e_f - e_contig).abs().max() / e_f.abs().max())
    assert rel < 1e-5, f"contiguity alone moved the encode by {rel:.2e}"


def test_rgb_operator_has_no_fusion_parameters():
    """`state_dict()` is DPVO's key set, with no gate parameters."""
    from dapevo.models.vonet import UpdateRGB

    keys = UpdateRGB(P).state_dict()
    assert not [k for k in keys if k.startswith("gate.")]
    # The DPVO checkpoint's correlation encoder takes one volume: 2 * 49 * P * P.
    assert keys["corr.0.weight"].shape[1] == 2 * 49 * P * P == 882


def test_corr_in_width_is_one_volume():
    """`corr_in_width` tracks the arch; `tracker.warmup()` sizes its dummy volume by it."""
    from dapevo.models.update import Update
    from dapevo.models.vonet import UpdateRGB

    assert Update(P).corr_in_width == 2 * 882
    assert UpdateRGB(P).corr_in_width == 882


# --- the network ---


def test_patchify_returns_the_dapevo_tuple():
    """Same 6-tuple shape as `DAPEVONet.patchify`, so the tracker body is shared."""
    from dapevo.models.vonet import DPVONet

    net = DPVONet().cuda().eval()
    img = torch.rand(1, 1, 3, H, W, device="cuda")
    with torch.no_grad():
        fmap, fmap_evt, gmap, gmap_evt, imap, patches = net.patchify(img, M)

    assert fmap_evt is None and gmap_evt is None, "the event slots must stay empty"
    assert fmap.shape == (1, 1, 128, H // 4, W // 4)
    assert gmap.shape == (1, M, 128, P, P)
    assert imap.shape == (1, M, net.DIM, 1, 1)
    assert patches.shape == (1, M, 3, P, P)


@pytest.mark.skipif(not DPVO_CKPT.exists(), reason=f"no DPVO checkpoint at {DPVO_CKPT}")
def test_dpvo_checkpoint_loads_completely():
    """Every parameter comes from the checkpoint; there is no designed init to fall back on."""
    from dapevo.models.vonet import DPVONet, load_dpvo_checkpoint

    net = DPVONet()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    n = load_dpvo_checkpoint(net, str(DPVO_CKPT), verbose=False)
    assert n > 0
    after = net.state_dict()
    unchanged = [k for k, v in before.items() if v.numel() and torch.equal(v, after[k])]
    # Norm affine params can match their init, so only the bulk must have changed.
    assert len(unchanged) < 0.1 * len(before), f"{len(unchanged)} tensors never loaded"


def test_checkpoint_mismatch_raises():
    """A checkpoint that leaves parameters unbound raises."""
    import tempfile

    from dapevo.models.vonet import DPVONet, load_dpvo_checkpoint

    with tempfile.NamedTemporaryFile(suffix=".pth") as f:
        torch.save({"update.corr.0.weight": torch.zeros(384, 882)}, f.name)
        with pytest.raises(ValueError, match="does not match DPVONet"):
            load_dpvo_checkpoint(DPVONet(), f.name, verbose=False)


# --- the tracker ---


def test_event_buffers_are_absent():
    """The event pyramids and `gmap_evt_` are never allocated."""
    tr = _tracker()
    assert tr.gmap_evt_ is None
    assert tr.fmap1_evt_ is None and tr.fmap2_evt_ is None
    assert tr.pyramid_evt is None
    assert tr.has_evt_ is None
    # The RGB side is untouched.
    assert tr.fmap1_rgb_ is not None and tr.gmap_ is not None


def test_corr_is_single_volume():
    """One `corr_fused` launch: 882 values per edge, not 1764."""
    tr = _tracker()
    for i in range(9):
        _packet(tr, float(i))
    assert tr.n >= 8, "tracker never initialized"

    with torch.no_grad():
        corr = tr.corr(tr.reproject())
    assert corr.shape[-1] == 882, f"expected one volume, got width {corr.shape[-1]}"
    assert corr.shape[1] == tr.pg.kk.numel()


def test_tracks_and_terminates():
    """End to end: the shared per-packet body runs on one modality."""
    tr = _tracker()
    for i in range(12):
        _packet(tr, float(i))
    assert tr.n >= 8
    poses, tstamps = tr.terminate()
    assert poses.shape == (12, 7) and tstamps.shape == (12,)
    # If every packet were declined the trajectory would stay at identity.
    assert float(abs(poses[:, :3]).max()) > 0.0


def test_runs_without_a_voxel():
    """Nothing in the hot path reads events, so a packet source may omit them."""
    tr = _tracker()
    for i in range(9):
        _packet(tr, float(i), voxel=None)
    assert tr.n >= 8


def test_culling_still_fires():
    """Keyframe culling is inherited, not bypassed."""
    tr = _tracker(keyframe_thresh=1e9)  # cull everything it is offered
    for i in range(16):
        _packet(tr, float(i))
    assert tr._n_culled > 0
    assert tr.cull_stats["retained_rgb_fraction"] == 1.0


# --- config wiring ---


def test_event_scorer_selector_is_rejected():
    """`patch_selector: event_scorer` raises: there is no event patchifier."""
    from dapevo.models.tracker import DPVOTracker
    from dapevo.models.vonet import DPVONet
    from tests.helpers import make_cfg

    net = DPVONet().cuda().eval()
    with pytest.raises(ValueError, match="no event patchifier"):
        DPVOTracker(make_cfg(M=M, patch_selector="event_scorer"), net, H, W)


def test_drop_modality_is_rejected():
    from dapevo.models.tracker import DPVOTracker
    from dapevo.models.vonet import DPVONet
    from tests.helpers import make_cfg

    net = DPVONet().cuda().eval()
    with pytest.raises(ValueError, match="nothing to drop"):
        DPVOTracker(make_cfg(M=M, drop_modality="evt"), net, H, W)


def test_runner_dispatches_on_arch():
    """`arch` reaches both builders, or a `dpvo` run would silently build DAPEVO."""
    from dapevo.config import DAPEVOConfig
    from dapevo.models.build import build_network, build_tracker
    from dapevo.models.tracker import DPVOTracker
    from dapevo.models.vonet import DPVONet

    cfg = DAPEVOConfig(
        arch="dpvo",
        patches_per_frame=M,
        checkpoint=None,
        update_compile=False,
        patchify_compile=False,
    )
    net = build_network(cfg)
    assert isinstance(net, DPVONet)
    tr = build_tracker(cfg, net, H, W, n_packets=64)
    assert isinstance(tr, DPVOTracker)


def test_fusion_fields_are_rejected_under_dpvo():
    """Fusion-only fields raise under `arch: dpvo` instead of being ignored."""
    from dapevo.config import DAPEVOConfig
    from dapevo.models.build import build_network

    for field, value in (("drop_modality", "evt"), ("gate_override", 0.5)):
        cfg = DAPEVOConfig(arch="dpvo", **{field: value})
        with pytest.raises(ValueError, match="meaningless"):
            build_network(cfg)


def test_unknown_arch_raises():
    from dapevo.config import DAPEVOConfig
    from dapevo.models.build import build_network

    with pytest.raises(ValueError, match="unknown arch"):
        build_network(DAPEVOConfig(arch="dpvo2"))


def test_dpvo_model_config_is_consistent():
    """`configs/model/dpvo.yaml` declares the RGB-only arch and a random selector."""
    import yaml

    repo = Path(__file__).resolve().parents[1]
    d = yaml.safe_load((repo / "configs/model/dpvo.yaml").read_text())
    assert d["arch"] == "dpvo"
    assert d["patch_selector"] == "random"
    # Every candidate is joint under this arch, so the event-only threshold does not apply.
    assert "keyframe_thresh_evt_only" not in d
