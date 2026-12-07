#include <torch/extension.h>

// CUDA forward declaration (defined in voxelize_kernel.cu).
torch::Tensor voxelize_cuda_forward(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor t,
    torch::Tensor pol,
    int H,
    int W,
    int nbins);

torch::Tensor voxelize_forward(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor t,
    torch::Tensor pol,
    int H,
    int W,
    int nbins) {
  return voxelize_cuda_forward(x, y, t, pol, H, W, nbins);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &voxelize_forward, "VOXELIZE forward (fused trilinear scatter)");
}
