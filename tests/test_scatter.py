"""`scatter_sum` (the training BA's reduction) against a plain loop reference.

Covers the call shape `differentiable_ba.py` uses: src `(b, E, ...)`, 1-D index, `dim=1`.
"""

import pytest
import torch

from dapevo.models.differentiable_ba import scatter_sum

_SHAPES = [
    ((1, 300, 6, 6), 16),
    ((1, 300, 6, 1), 16),
    ((2, 300, 6), 7),
    ((1, 300, 1, 1), 300),
    ((1, 1, 6, 6), 4),
    ((1, 0, 6, 6), 4),
]


def _reference(src, index, dim_size):
    """out[:, index[e]] += src[:, e], one edge at a time."""
    out = src.new_zeros((src.shape[0], dim_size, *src.shape[2:]))
    for e in range(src.shape[1]):
        out[:, index[e]] += src[:, e]
    return out


@pytest.mark.parametrize("shape,n", _SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_the_loop_reference(shape, n, dtype):
    """Same values, including repeated indices, empty rows and an empty edge set."""
    torch.manual_seed(0)
    src = torch.randn(shape, dtype=torch.float64)
    index = torch.randint(0, n, (shape[1],))
    expect = _reference(src, index, n).to(dtype)
    got = scatter_sum(src.to(dtype), index, dim=1, dim_size=n)
    assert got.shape == expect.shape
    torch.testing.assert_close(
        got,
        expect,
        rtol=1e-5 if dtype == torch.float32 else 0,
        atol=1e-5 if dtype == torch.float32 else 1e-12,
    )


def test_gradient_is_a_gather():
    """d(sum)/d(src) routes each output gradient back to the edges that fed it."""
    torch.manual_seed(1)
    src = torch.randn(1, 50, 6, dtype=torch.float64, requires_grad=True)
    index = torch.randint(0, 9, (50,))
    g = torch.randn(1, 9, 6, dtype=torch.float64)
    (grad,) = torch.autograd.grad(scatter_sum(src, index, dim=1, dim_size=9), src, g)
    assert torch.equal(grad, g[:, index])
    assert torch.autograd.gradcheck(lambda s: scatter_sum(s, index, dim=1, dim_size=9), (src,))


def test_dim_size_pads_trailing_rows():
    """Rows past the largest index stay zero, so `dim_size` controls the output length."""
    out = scatter_sum(torch.ones(1, 3, 2), torch.tensor([0, 0, 1]), dim=1, dim_size=5)
    assert out[0, :, 0].tolist() == [2.0, 1.0, 0.0, 0.0, 0.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu_under_deterministic_algorithms():
    """On CUDA the kernel is scatter_add_; with determinism on it equals the CPU result."""
    torch.manual_seed(2)
    src = torch.randn(1, 4000, 6, 6)
    index = torch.randint(0, 64, (4000,))
    cpu = scatter_sum(src, index, dim=1, dim_size=64)
    torch.use_deterministic_algorithms(True)
    try:
        gpu = scatter_sum(src.cuda(), index.cuda(), dim=1, dim_size=64).cpu()
    finally:
        torch.use_deterministic_algorithms(False)
    torch.testing.assert_close(gpu, cpu, rtol=1e-5, atol=1e-5)
