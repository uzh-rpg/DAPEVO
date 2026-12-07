"""The fp16 inference path of `Update`: the static half module matches autocast on
`delta` and `weight`, and the compiled operator matches eager as the edge count changes.
"""

from __future__ import annotations

import pytest
import torch

from dapevo.models.layout import AggLayout
from dapevo.models.update import DIM, Update

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 path needs CUDA")

P = 3
CORR_DIM = 2 * 49 * P * P


def _edge_set(M, L, frames, dev):
    """Small DPVO-style forward+backward edge set (offset in [-(L-1), L-1])."""
    p = torch.arange(M, device=dev)
    ii, jj, kk = [], [], []

    def add(s, pf, t):
        kk.append(pf * M + p)
        jj.append(torch.full((M,), t, device=dev))
        ii.append(torch.full((M,), s, device=dev))

    for c in range(frames):
        for s in range(max(0, c - (L - 1)), c):
            add(s, s, c)
        for t in range(max(0, c - (L - 1)), c + 1):
            add(c, c, t)
    return (torch.cat(ii).long(), torch.cat(jj).long(), torch.cat(kk).long())


def test_fp16_static_matches_autocast_on_delta_weight():
    dev = "cuda"
    torch.manual_seed(0)
    M, L, frames = 96, 13, 10
    ii, jj, kk = _edge_set(M, L, frames, dev)
    E = ii.numel()
    net = torch.randn(1, E, DIM, device=dev, dtype=torch.half)
    ctx = torch.randn(1, E, DIM, device=dev, dtype=torch.half)
    # The operator consumes both modalities' volumes concatenated.
    corr = torch.randn(1, E, 2 * CORR_DIM, device=dev, dtype=torch.half)

    u = Update(P).to(dev).eval()
    layout = AggLayout.build(ii, jj, kk)

    # A) autocast
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        _, (dA, wA, _) = u.forward(net, ctx, corr, ii, jj, kk, layout=layout)
    # B) static fp16: half module, half inputs, no autocast
    u16 = Update(P).to(dev).eval()
    u16.load_state_dict(u.state_dict())
    u16 = u16.half()
    with torch.no_grad():
        _, (dB, wB, _) = u16.forward(net, ctx, corr, ii, jj, kk, layout=layout)

    assert torch.isfinite(dB).all() and torch.isfinite(wB).all()
    # Both paths quantize the same fp32 math, so they agree to fp16 tolerance.
    assert torch.allclose(dA.float(), dB.float(), atol=5e-3, rtol=1e-2), (
        (dA.float() - dB.float()).abs().max().item()
    )
    assert torch.allclose(wA.float(), wB.float(), atol=5e-3, rtol=1e-2), (
        (wA.float() - wB.float()).abs().max().item()
    )


def test_compiled_operator_matches_eager_and_survives_a_changing_edge_count():
    """`update_compile: true` returns eager's `delta`/`weight` while `E` changes between calls."""
    pytest.importorskip("triton", reason="torch.compile inductor backend needs triton")
    dev = "cuda"
    torch.manual_seed(0)
    M, L, frames = 96, 13, 10
    ii, jj, kk = _edge_set(M, L, frames, dev)
    E = ii.numel()
    u = Update(P).to(dev).eval().half()
    net = torch.randn(1, E, DIM, device=dev, dtype=torch.half)
    ctx = torch.randn(1, E, DIM, device=dev, dtype=torch.half)
    corr = torch.randn(1, E, 2 * CORR_DIM, device=dev, dtype=torch.half)

    try:
        compiled = torch.compile(u, dynamic=True)
        for drop in (0, 97, 512):
            sl = slice(0, E - drop)
            lo = AggLayout.build(ii[sl], jj[sl], kk[sl])
            args = (net[:, sl], ctx[:, sl], corr[:, sl], ii[sl], jj[sl], kk[sl])
            with torch.no_grad():
                _, (dE, wE, _) = u.forward(*args, layout=lo)
                _, (dC, wC, _) = compiled(*args, layout=lo)
            assert torch.isfinite(dC).all() and torch.isfinite(wC).all()
            # Same math, different fusion and reduction order: fp16 tolerance.
            assert torch.allclose(dE.float(), dC.float(), atol=5e-3, rtol=1e-2), (
                f"E={E - drop}: {(dE.float() - dC.float()).abs().max().item()}"
            )
            assert torch.allclose(wE.float(), wC.float(), atol=5e-3, rtol=1e-2), (
                f"E={E - drop}: {(wE.float() - wC.float()).abs().max().item()}"
            )
    finally:
        # Compiled code and its guards are process-global; do not leak them to other tests.
        torch._dynamo.reset()
