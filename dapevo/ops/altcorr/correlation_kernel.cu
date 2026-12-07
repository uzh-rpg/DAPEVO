#include <torch/extension.h>
#include <THC/THCAtomics.cuh>
#include <ATen/cuda/CUDAContext.h>   // at::cuda::getCurrentCUDAStream()
#include <vector>
#include <iostream>
#include <cuda_fp16.h>
#include <algorithm>
#include <type_traits>

using namespace torch::indexing;

#define THREADS 256
#define BLOCKS(n) (n + THREADS - 1) / THREADS

__forceinline__ __device__
bool within_bounds(int h, int w, int H, int W) {
  return h >= 0 && h < H && w >= 0 && w < W;
}

template <typename scalar_t>
__global__ void patchify_forward_kernel(int R,
    const torch::PackedTensorAccessor32<scalar_t,4,torch::RestrictPtrTraits> net,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> coords,
    torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> patches)
{
  // diameter
  const int D = 2*R + 2;

  const int B = coords.size(0);
  const int M = coords.size(1);
  const int C = net.size(1);
  const int H = net.size(2);
  const int W = net.size(3);

  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < B * M * D * D) {
    const int ii = n % D; n /= D;
    const int jj = n % D; n /= D;
    const int  m = n % M; n /= M;

    const float x = coords[n][m][0];
    const float y = coords[n][m][1];
    const int i = static_cast<int>(floor(y)) + (ii - R);
    const int j = static_cast<int>(floor(x)) + (jj - R);

    if (within_bounds(i, j, H, W)) {
      for (int k=0; k<C; k++)
        patches[n][m][k][ii][jj] = net[n][k][i][j];
    }
  }
}

template <typename scalar_t>
__global__ void patchify_backward_kernel(int R,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> patch_gradient,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> coords,
    torch::PackedTensorAccessor32<scalar_t,4,torch::RestrictPtrTraits> gradient)
{
  // diameter
  const int D = 2*R + 2;

  const int B = coords.size(0);
  const int M = coords.size(1);
  const int C = gradient.size(1);
  const int H = gradient.size(2);
  const int W = gradient.size(3);

  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < B * M * D * D) {
    const int ii = n % D; n /= D;
    const int jj = n % D; n /= D;
    const int  m = n % M; n /= M;

    const float x = coords[n][m][0];
    const float y = coords[n][m][1];
    const int i = static_cast<int>(floor(y)) + (ii - R);
    const int j = static_cast<int>(floor(x)) + (jj - R);

    if (within_bounds(i, j, H, W)) {
      for (int k=0; k<C; k++)
        atomicAdd(&gradient[n][k][i][j], patch_gradient[n][m][k][ii][jj]);
    }
  }
}

template <typename scalar_t>
__global__ void corr_forward_kernel(int R,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap1,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap2,
    const torch::PackedTensorAccessor32<float,5,torch::RestrictPtrTraits> coords,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> us,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> vs,
    torch::PackedTensorAccessor32<scalar_t,6,torch::RestrictPtrTraits> corr)
{
  // diameter
  const int D = 2*R + 2;

  const int B = coords.size(0);
  const int M = coords.size(1);
  const int H = coords.size(3);
  const int W = coords.size(4);

  const int C = fmap1.size(2);
  const int H2 = fmap2.size(3);
  const int W2 = fmap2.size(4);

  int n = blockIdx.x * blockDim.x + threadIdx.x;

  if (n < B * M * H * W * D * D) {
    const int jj = n % D; n /= D;
    const int ii = n % D; n /= D;
    const int j0 = n % W; n /= W;
    const int i0 = n % H; n /= H;
    const int  m = n % M; n /= M;

    const int ix = us[m];
    const int jx = vs[m];

    const float x = coords[n][m][0][i0][j0];
    const float y = coords[n][m][1][i0][j0];

    const int i1 = static_cast<int>(floor(y)) + (ii - R);
    const int j1 = static_cast<int>(floor(x)) + (jj - R);

    scalar_t s = 0;
    if (within_bounds(i1, j1, H2, W2)) {

      #pragma unroll 8
      for (int i=0; i<C; i+=8) {
        scalar_t f1[8]; for (int j=0; j<8; j++) f1[j] = fmap1[n][ix][i+j][i0][j0];
        scalar_t f2[8]; for (int j=0; j<8; j++) f2[j] = fmap2[n][jx][i+j][i1][j1];

        #pragma unroll
        for (int j=0; j<8; j++) s += f1[j] * f2[j];
      }
    }

    corr[n][m][ii][jj][i0][j0] = s;
  }
}


template <typename scalar_t>
__global__ void corr_backward_kernel(int R,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap1,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap2,
    const torch::PackedTensorAccessor32<float,5,torch::RestrictPtrTraits> coords,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> us,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> vs,
    const torch::PackedTensorAccessor32<float,6,torch::RestrictPtrTraits> corr_grad,
    torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap1_grad,
    torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap2_grad)
{
  // diameter
  const int D = 2*R + 2;

  const int B = coords.size(0);
  const int M = coords.size(1);
  const int H = coords.size(3);
  const int W = coords.size(4);

  const int C = fmap1.size(2);
  const int H2 = fmap2.size(3);
  const int W2 = fmap2.size(4);

  int n = blockIdx.x * blockDim.x + threadIdx.x;

  if (n < B * M * H * W * D * D) {
    const int jj = n % D; n /= D;
    const int ii = n % D; n /= D;
    const int j0 = n % W; n /= W;
    const int i0 = n % H; n /= H;
    const int  m = n % M; n /= M;

    const int ix = us[m];
    const int jx = vs[m];

    const float x = coords[n][m][0][i0][j0];
    const float y = coords[n][m][1][i0][j0];

    const int i1 = static_cast<int>(floor(y)) + (ii - R);
    const int j1 = static_cast<int>(floor(x)) + (jj - R);

    const scalar_t g = (scalar_t) corr_grad[n][m][ii][jj][i0][j0];

    if (within_bounds(i1, j1, H2, W2)) {
      #pragma unroll 32
      for (int i=0; i<C; i++) {
        atomicAdd(&fmap1_grad[n][ix][i][i0][j0], g * fmap2[n][jx][i][i1][j1]);
        atomicAdd(&fmap2_grad[n][jx][i][i1][j1], g * fmap1[n][ix][i][i0][j0]);
      }
    }
  }
}


// Fused, inference-only correlation over both pyramid levels. One block per edge.
// The descriptors of the patch's P*P cells are loaded into shared memory once. Per
// level, the union of the cells' D x D search windows is staged in shared memory, CH
// channels at a time, if it fits CAP x CAP; otherwise each cell reads the pyramid
// directly. The result is blended bilinearly and written in the (1, E, 2*49*P*P) layout:
//   ((((wjj*Dm + wii)*P + i0)*P + j0)*2 + lvl),  Dm = D-1 = 7.
template <typename scalar_t>
__global__ void corr_union_blend_kernel(int R, int CH, int CAP,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> gmap,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap0,
    const torch::PackedTensorAccessor32<scalar_t,5,torch::RestrictPtrTraits> fmap1,
    const torch::PackedTensorAccessor32<float,5,torch::RestrictPtrTraits> coords,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> us,
    const torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> vs,
    torch::PackedTensorAccessor32<scalar_t,3,torch::RestrictPtrTraits> out)
{
  const int D = 2*R + 2, Dm = D - 1, NG = D * D, NB = Dm * Dm;
  const int C = gmap.size(2), P = coords.size(3), NC = P * P;   // NC == 9
  const int m = blockIdx.x, ix = us[m], jx = vs[m];
  const int tid = threadIdx.x, nthreads = blockDim.x;

  // The pyramids are channels-last, (1, mem, H, W, C).
  const int H0 = fmap0.size(2), W0 = fmap0.size(3);
  const int H1 = fmap1.size(2), W1 = fmap1.size(3);

  // shared: per-cell blend/origin scalars | descriptors | staged box (aliased by grid)
  extern __shared__ char smem[];
  float* sdx = reinterpret_cast<float*>(smem);              // NC  fractional x
  float* sdy = sdx + NC;                                    // NC  fractional y
  int*   sox = reinterpret_cast<int*>(sdy + NC);            // NC  window origin x
  int*   soy = sox + NC;                                    // NC  window origin y
  scalar_t* desc = reinterpret_cast<scalar_t*>(soy + NC);   // NC*C descriptors
  scalar_t* win  = desc + NC * C;                           // CAP*CAP*CH staged box
  float* grid = reinterpret_cast<float*>(win);              // NC*NG, aliases dead `win`

  for (int idx = tid; idx < NC * C; idx += nthreads)
    desc[idx] = gmap[0][ix][idx % C][(idx / C) / P][(idx / C) % P];

  for (int lvl = 0; lvl < 2; lvl++) {
    const float sc = (lvl == 0) ? 1.0f : 0.25f;
    const int H2 = (lvl == 0) ? H0 : H1;
    const int W2 = (lvl == 0) ? W0 : W1;

    __syncthreads();
    if (tid < NC) {
      const float x = coords[0][m][0][tid / P][tid % P] * sc;
      const float y = coords[0][m][1][tid / P][tid % P] * sc;
      sdx[tid] = x - floorf(x);
      sdy[tid] = y - floorf(y);
      sox[tid] = static_cast<int>(floorf(x)) - R;
      soy[tid] = static_cast<int>(floorf(y)) - R;
    }
    __syncthreads();

    int lox = sox[0], hix = sox[0], loy = soy[0], hiy = soy[0];
    for (int k = 1; k < NC; k++) {
      lox = min(lox, sox[k]); hix = max(hix, sox[k]);
      loy = min(loy, soy[k]); hiy = max(hiy, soy[k]);
    }
    const int bw = hix - lox + D, bh = hiy - loy + D, NP = bw * bh;

    // Whole box off-frame: every dot is 0, so write zeros and skip the staging.
    if (loy + bh <= 0 || loy >= H2 || lox + bw <= 0 || lox >= W2) {
      for (int idx = tid; idx < NC * NB; idx += nthreads) {
        const int cell = idx / NB, o = idx % NB;
        const int wii = o / Dm, wjj = o % Dm;
        out[0][m][((((wjj * Dm + wii) * P + cell / P) * P + cell % P) * 2 + lvl)]
            = static_cast<scalar_t>(0);
      }
      continue;
    }

    if (bw <= CAP && bh <= CAP) {
      float acc[2][9];
      #pragma unroll
      for (int s = 0; s < 2; s++)
        #pragma unroll
        for (int k = 0; k < 9; k++) acc[s][k] = 0.0f;

      for (int cs = 0; cs < C; cs += CH) {
        __syncthreads();
        if (sizeof(scalar_t) == 2) {
          // Half precision, channels-last: one 16-byte load fetches 8 channels.
          const int nvec = CH / 8;
          for (int idx = tid; idx < NP * nvec; idx += nthreads) {
            const int p = idx / nvec, cl0 = (idx % nvec) * 8;
            const int gy = loy + p / bw, gx = lox + p % bw;
            scalar_t tmp[8];
            if (within_bounds(gy, gx, H2, W2)) {
              const scalar_t* src = (lvl == 0) ? &fmap0[0][jx][gy][gx][cs + cl0]
                                               : &fmap1[0][jx][gy][gx][cs + cl0];
              *reinterpret_cast<uint4*>(tmp) = *reinterpret_cast<const uint4*>(src);
            } else {
              #pragma unroll
              for (int q = 0; q < 8; q++) tmp[q] = static_cast<scalar_t>(0);
            }
            #pragma unroll
            for (int q = 0; q < 8; q++) win[(cl0 + q) * NP + p] = tmp[q];
          }
        } else {
          for (int idx = tid; idx < NP * CH; idx += nthreads) {
            const int cl = idx / NP, p = idx % NP;
            const int gy = loy + p / bw, gx = lox + p % bw;
            scalar_t v;
            if (!within_bounds(gy, gx, H2, W2)) {
              v = static_cast<scalar_t>(0);
            } else {
              v = (lvl == 0) ? fmap0[0][jx][gy][gx][cs + cl]
                             : fmap1[0][jx][gy][gx][cs + cl];
            }
            win[cl * NP + p] = v;
          }
        }
        __syncthreads();
        for (int slot = 0; slot < 2; slot++) {
          const int p = tid + slot * nthreads;
          if (p >= NP) break;
          // Two channels per step: a half-precision descriptor pair is one 32-bit load.
          for (int cl = 0; cl < CH; cl += 2) {
            const float w0 = static_cast<float>(win[cl * NP + p]);
            const float w1 = static_cast<float>(win[(cl + 1) * NP + p]);
            #pragma unroll
            for (int k = 0; k < 9; k++) {
              const scalar_t* dp = &desc[k * C + cs + cl];
              float a0, a1;
              if constexpr (sizeof(scalar_t) == 2) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(dp));
                a0 = f.x; a1 = f.y;
              } else {
                a0 = static_cast<float>(dp[0]); a1 = static_cast<float>(dp[1]);
              }
              acc[slot][k] += a0 * w0;
              acc[slot][k] += a1 * w1;
            }
          }
        }
      }

      __syncthreads();                      // `win` now dead; `grid` may overwrite it
      for (int slot = 0; slot < 2; slot++) {
        const int p = tid + slot * nthreads;
        if (p >= NP) break;
        const int py = p / bw, px = p % bw;
        #pragma unroll
        for (int k = 0; k < 9; k++) {
          const int ii = py - (soy[k] - loy), jj = px - (sox[k] - lox);
          if (ii >= 0 && ii < D && jj >= 0 && jj < D) grid[k * NG + ii * D + jj] = acc[slot][k];
        }
      }
    } else {
      __syncthreads();                      // nothing staged; `grid` free to use
      for (int d = tid; d < NC * NG; d += nthreads) {
        const int cell = d / NG, pos = d % NG;
        const int i1 = soy[cell] + pos / D, j1 = sox[cell] + pos % D;
        float s = 0.0f;
        if (within_bounds(i1, j1, H2, W2)) {
          for (int c = 0; c < C; c++) {
            const scalar_t fv = (lvl == 0) ? fmap0[0][jx][i1][j1][c]
                                           : fmap1[0][jx][i1][j1][c];
            s += static_cast<float>(desc[cell * C + c]) * static_cast<float>(fv);
          }
        }
        grid[d] = s;
      }
    }

    __syncthreads();
    for (int idx = tid; idx < NC * NB; idx += nthreads) {
      const int cell = idx / NB, o = idx % NB;
      const int wii = o / Dm, wjj = o % Dm;
      const float dx = sdx[cell], dy = sdy[cell];
      const float* g = grid + cell * NG;
      const float v = (1-dx)*(1-dy)*g[(wii)*D + wjj]   + (dx)*(1-dy)*g[(wii)*D + wjj+1]
                    + (1-dx)*(dy) *g[(wii+1)*D + wjj] + (dx)*(dy) *g[(wii+1)*D + wjj+1];
      out[0][m][((((wjj * Dm + wii) * P + cell / P) * P + cell % P) * 2 + lvl)]
          = static_cast<scalar_t>(v);
    }
  }
}


std::vector<torch::Tensor> corr_union_cuda_forward(
  torch::Tensor gmap,
  torch::Tensor fmap0,
  torch::Tensor fmap1,
  torch::Tensor coords,
  torch::Tensor us,
  torch::Tensor vs,
  int radius,
  int chunk,
  int cap)
{
  const int E = coords.size(1);
  const int P = coords.size(3);
  const int R = radius;
  const int D = 2 * R + 2;
  const int C = gmap.size(2);
  const int OUT = 2 * (D - 1) * (D - 1) * (P * P);
  const int threads = 128;

  TORCH_CHECK(chunk % 8 == 0,
              "staging loads 8 channels per instruction: chunk must be a multiple of 8");
  TORCH_CHECK(P * P <= 9, "union kernel assumes P <= 3 (9 accumulators per thread)");
  TORCH_CHECK(cap >= D, "cap must be at least the window diameter");
  TORCH_CHECK(cap * cap <= 2 * threads, "cap too large: 2 union positions per thread");
  TORCH_CHECK(chunk > 0 && chunk % 2 == 0 && C % chunk == 0,
              "chunk must be even and divide the channel count");

  auto out = torch::empty({1, E, OUT}, gmap.options());
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(gmap.scalar_type(), "corr_union_blend_kernel", ([&] {
      const size_t hdr  = sizeof(float) * 2 * P * P + sizeof(int) * 2 * P * P;
      // `grid` aliases `win`, so the staged box must be at least as large.
      const size_t body = max(sizeof(scalar_t) * cap * cap * chunk,
                              sizeof(float) * P * P * D * D);
      const size_t shmem = hdr + sizeof(scalar_t) * P * P * C + body;
      corr_union_blend_kernel<scalar_t>
          <<<E, threads, shmem, at::cuda::getCurrentCUDAStream()>>>(
        radius, chunk, cap,
        gmap.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
        fmap0.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
        fmap1.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
        coords.packed_accessor32<float,5,torch::RestrictPtrTraits>(),
        us.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
        vs.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
        out.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>());
  }));

  return { out };
}


std::vector<torch::Tensor> corr_cuda_forward(
  torch::Tensor fmap1,
  torch::Tensor fmap2,
  torch::Tensor coords,
  torch::Tensor ii,
  torch::Tensor jj,
  int radius)
{
  const int B = coords.size(0);
  const int M = coords.size(1);

  const int H = coords.size(3);
  const int W = coords.size(4);
  const int D = 2 * radius + 2;

  auto opts = fmap1.options();
  auto corr = torch::empty({B, M, D, D, H, W}, opts);

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(fmap1.scalar_type(), "corr_forward_kernel", ([&] {
      corr_forward_kernel<scalar_t><<<BLOCKS(B * M * H * W * D * D), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(radius,
        fmap1.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
        fmap2.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
        coords.packed_accessor32<float,5,torch::RestrictPtrTraits>(),
        ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
        jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
        corr.packed_accessor32<scalar_t,6,torch::RestrictPtrTraits>());
  }));

  torch::Tensor x = coords.index({Slice(), Slice(), 0, None, None});
  torch::Tensor y = coords.index({Slice(), Slice(), 1, None, None});
  torch::Tensor dx = x - x.floor(); dx = dx.to(fmap1.dtype());
  torch::Tensor dy = y - y.floor(); dy = dy.to(fmap2.dtype());

  torch::Tensor out;
  out  = (1 - dx) * (1 - dy) * corr.index({Slice(), Slice(), Slice(0, D-1), Slice(0, D-1)});
  out +=     (dx) * (1 - dy) * corr.index({Slice(), Slice(), Slice(0, D-1), Slice(1, D-0)});
  out += (1 - dx) *     (dy) * corr.index({Slice(), Slice(), Slice(1, D-0), Slice(0, D-1)});
  out +=     (dx) *     (dy) * corr.index({Slice(), Slice(), Slice(1, D-0), Slice(1, D-0)});

  return { out.permute({0,1,3,2,4,5}) };
}


std::vector<torch::Tensor> corr_cuda_backward(
  torch::Tensor fmap1,
  torch::Tensor fmap2,
  torch::Tensor coords,
  torch::Tensor ii,
  torch::Tensor jj,
  torch::Tensor grad,
  int radius)
{
  const int B = coords.size(0);
  const int M = coords.size(1);

  const int H = coords.size(3);
  const int W = coords.size(4);
  const int D = 2 * radius + 2;
   
  grad = grad.permute({0,1,3,2,4,5}).contiguous();
  torch::Tensor x = coords.index({Slice(), Slice(), 0, None, None});
  torch::Tensor y = coords.index({Slice(), Slice(), 1, None, None});
  torch::Tensor dx = x - x.floor();
  torch::Tensor dy = y - y.floor();

  auto opts = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
  torch::Tensor g1 = torch::zeros({B, M, D, D, H, W}, grad.options());
  torch::Tensor g2 = torch::zeros({B, M, D, D, H, W}, grad.options());
  torch::Tensor g3 = torch::zeros({B, M, D, D, H, W}, grad.options());
  torch::Tensor g4 = torch::zeros({B, M, D, D, H, W}, grad.options());
  
  g1.index_put_({Slice(), Slice(), Slice(0, D-1), Slice(0, D-1)}, (1 - dx) * (1 - dy) * grad);
  g2.index_put_({Slice(), Slice(), Slice(0, D-1), Slice(1, D-0)},     (dx) * (1 - dy) * grad); 
  g3.index_put_({Slice(), Slice(), Slice(1, D-0), Slice(0, D-1)}, (1 - dx) *     (dy) * grad);
  g4.index_put_({Slice(), Slice(), Slice(1, D-0), Slice(1, D-0)},     (dx) *     (dy) * grad);

  torch::Tensor corr_grad = g1 + g2 + g3 + g4;
  auto fmap1_grad = torch::zeros_like(fmap1);
  auto fmap2_grad = torch::zeros_like(fmap2);

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(fmap1.scalar_type(), "corr_backward_kernel", ([&] {
    corr_backward_kernel<scalar_t><<<BLOCKS(B * M * H * W * D * D), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(radius,
      fmap1.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
      fmap2.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
      coords.packed_accessor32<float,5,torch::RestrictPtrTraits>(),
      ii.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      jj.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
      corr_grad.packed_accessor32<float,6,torch::RestrictPtrTraits>(),
      fmap1_grad.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
      fmap2_grad.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>());
  }));

  return {fmap1_grad, fmap2_grad};
}

std::vector<torch::Tensor> patchify_cuda_forward(
  torch::Tensor net, torch::Tensor coords, int radius)
{
  const int B = coords.size(0);
  const int M = coords.size(1);
  const int C = net.size(1);
  const int D = 2 * radius + 2;

  auto opts = net.options();
  auto patches = torch::zeros({B, M, C, D, D}, opts);

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(net.scalar_type(), "patchify_forward_kernel", ([&] {
      patchify_forward_kernel<scalar_t><<<BLOCKS(B * M * D * D), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(radius,
        net.packed_accessor32<scalar_t,4,torch::RestrictPtrTraits>(),
        coords.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
        patches.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>());
  }));

  return { patches };
}


std::vector<torch::Tensor> patchify_cuda_backward(
  torch::Tensor net,
  torch::Tensor coords,
  torch::Tensor gradient,
  int radius)
{
  const int B = coords.size(0);
  const int M = coords.size(1);
  const int C = net.size(1);
  const int H = net.size(2);
  const int W = net.size(3);
  const int D = 2 * radius + 2;
  
  torch::Tensor net_gradient = torch::zeros_like(net);
  
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(net.scalar_type(), "patchify_backward_kernel", ([&] {
    patchify_backward_kernel<scalar_t><<<BLOCKS(B * M * D * D), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(radius,
      gradient.packed_accessor32<scalar_t,5,torch::RestrictPtrTraits>(),
      coords.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
      net_gradient.packed_accessor32<scalar_t,4,torch::RestrictPtrTraits>());
  }));

  return { net_gradient };
}