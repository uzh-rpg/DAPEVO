"""Build the CUDA extensions of the `dapevo` package.

    dapevo.lietorch_backends   lietorch SE3 ops
    dapevo.cuda_corr           patch correlation
    dapevo.cuda_ba             windowed local bundle adjustment
    dapevo.cuda_voxelize       event voxelization

The lietorch, correlation and bundle-adjustment kernels come from DPVO/DEVO.
`CUDAExtension` needs torch at build time, so install with build isolation disabled:

    pip install -e . --no-build-isolation
"""

import os
import os.path as osp
import shutil
import sys

from setuptools import setup


def _set_cuda_home() -> None:
    """Point CUDA_HOME at the toolkit that owns the `nvcc` on PATH, following symlinks.

    Without CUDA_HOME, torch takes the parent of `nvcc`'s directory as the toolkit root
    without resolving symlinks. NVIDIA's apt packages link /usr/bin/nvcc to
    /usr/local/cuda-X.Y/bin/nvcc, so torch would look for the CUDA headers in
    /usr/include and fail with `cuda_runtime.h: No such file or directory`.
    Must run before torch.utils.cpp_extension is imported: it reads CUDA_HOME on import.
    """
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return  # torch falls back to /usr/local/cuda
    home = osp.dirname(osp.dirname(osp.realpath(nvcc)))
    if osp.isfile(osp.join(home, "include", "cuda_runtime.h")):
        os.environ["CUDA_HOME"] = home


_set_cuda_home()

from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402

ROOT = osp.dirname(osp.abspath(__file__))
PKG = osp.join(ROOT, "dapevo")


def _eigen_include() -> str:
    """Eigen 3.4 headers: a copy unpacked in dapevo/_extern, the conda package, or apt's."""
    candidates = [
        osp.join(PKG, "_extern", "eigen-3.4.0"),
        osp.join(sys.prefix, "include", "eigen3"),
        "/usr/include/eigen3",  # apt install libeigen3-dev (e.g. Jetson, no conda)
    ]
    for path in candidates:
        if osp.isfile(osp.join(path, "Eigen", "Core")):
            return path
    raise SystemExit(
        "Eigen headers not found. Install them with `conda install -c conda-forge "
        "eigen=3.4.0`, `sudo apt install libeigen3-dev`, or unpack eigen-3.4.0 into "
        "dapevo/_extern/ (see the README)."
    )


EIGEN = _eigen_include()

setup(
    ext_modules=[
        CUDAExtension(
            "dapevo.cuda_corr",
            sources=[
                "dapevo/ops/altcorr/correlation.cpp",
                "dapevo/ops/altcorr/correlation_kernel.cu",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
        CUDAExtension(
            "dapevo.cuda_voxelize",
            sources=[
                "dapevo/ops/voxelize/voxelize.cpp",
                "dapevo/ops/voxelize/voxelize_kernel.cu",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
        CUDAExtension(
            "dapevo.cuda_ba",
            sources=[
                "dapevo/ops/fastba/ba.cpp",
                "dapevo/ops/fastba/ba_cuda.cu",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
        CUDAExtension(
            "dapevo.lietorch_backends",
            sources=[
                "dapevo/ops/lietorch/src/lietorch.cpp",
                "dapevo/ops/lietorch/src/lietorch_gpu.cu",
                "dapevo/ops/lietorch/src/lietorch_cpu.cpp",
            ],
            include_dirs=[osp.join(PKG, "ops", "lietorch", "include"), EIGEN],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
