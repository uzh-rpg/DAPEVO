#include <torch/extension.h>
// ATen's header, not the deprecated `THC/` shim.
#include <ATen/cuda/Atomic.cuh>
#include <vector>

// Trilinear event voxelization in one pass: each thread scatters one event's (up to) 8
// contributions into the (nbins, H, W) grid with atomicAdd. Weights are computed in
// double, as in the reference dapevo/stream/voxelization.py::to_voxel_grid.

#define THREADS 256
#define BLOCKS(n) (((n) + THREADS - 1) / THREADS)

__global__ void voxelize_forward_kernel(
    const torch::PackedTensorAccessor32<float, 1, torch::RestrictPtrTraits> x,
    const torch::PackedTensorAccessor32<float, 1, torch::RestrictPtrTraits> y,
    const torch::PackedTensorAccessor32<double, 1, torch::RestrictPtrTraits> t,
    const torch::PackedTensorAccessor32<float, 1, torch::RestrictPtrTraits> pol,
    torch::PackedTensorAccessor32<float, 1, torch::RestrictPtrTraits> voxel,
    int N, int H, int W, int nbins)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;

  const double xf = static_cast<double>(x[n]);
  const double yf = static_cast<double>(y[n]);
  const double tf = t[n];
  const double p  = static_cast<double>(pol[n]);

  const int x0 = static_cast<int>(floor(xf));
  const int y0 = static_cast<int>(floor(yf));
  const int t0 = static_cast<int>(floor(tf));

  // Corners {floor, floor+1} in each of x, y, t; an out-of-range corner is dropped.
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const int ti = t0 + dt;
    if (ti < 0 || ti >= nbins) continue;
    const double wt = 1.0 - fabs(static_cast<double>(ti) - tf);
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
      const int yi = y0 + dy;
      if (yi < 0 || yi >= H) continue;
      const double wy = 1.0 - fabs(static_cast<double>(yi) - yf);
      #pragma unroll
      for (int dx = 0; dx < 2; ++dx) {
        const int xi = x0 + dx;
        if (xi < 0 || xi >= W) continue;
        const double wx = 1.0 - fabs(static_cast<double>(xi) - xf);
        const float w = static_cast<float>(p * wx * wy * wt);
        atomicAdd(&voxel[(ti * H + yi) * W + xi], w);
      }
    }
  }
}

// Allocates the (nbins, H, W) zero grid and launches one thread per event. `x`, `y`,
// `pol` are float32 (N,), `t` is the float64 (N,) already normalized to [0, nbins-1].
torch::Tensor voxelize_cuda_forward(
    torch::Tensor x, torch::Tensor y, torch::Tensor t, torch::Tensor pol,
    int H, int W, int nbins)
{
  const int N = x.size(0);
  auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(x.device());
  torch::Tensor voxel = torch::zeros({nbins, H, W}, opts);
  if (N == 0) return voxel;

  auto voxel_flat = voxel.view({-1});
  voxelize_forward_kernel<<<BLOCKS(N), THREADS>>>(
      x.packed_accessor32<float, 1, torch::RestrictPtrTraits>(),
      y.packed_accessor32<float, 1, torch::RestrictPtrTraits>(),
      t.packed_accessor32<double, 1, torch::RestrictPtrTraits>(),
      pol.packed_accessor32<float, 1, torch::RestrictPtrTraits>(),
      voxel_flat.packed_accessor32<float, 1, torch::RestrictPtrTraits>(),
      N, H, W, nbins);

  return voxel;
}
