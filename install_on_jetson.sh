#!/usr/bin/env bash
# Set up DAPEVO on a Jetson Orin without conda (JetPack with CUDA 13, Ubuntu 24.04,
# Python 3.12, aarch64). Tested on an Orin NX, L4T R39.2, CUDA 13.2. Inference only.
#
# Run from the repository root:
#   ./install_on_jetson.sh
#   source .venv/bin/activate
#
# Installs the system packages (python3-venv, python3-dev, Eigen 3.4.0) with apt,
# creates .venv, installs PyTorch's CUDA 13 aarch64 wheel and builds DAPEVO.
set -euo pipefail

TORCH_VERSION=2.9.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130
VENV=.venv

sudo apt-get update
sudo apt-get install -y python3-venv python3-dev libeigen3-dev

python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# torchvision is left out: inference does not use it.
# The wheel has no sm_87 (Orin) kernels, but its sm_80 ones run on sm_87: CUDA
# binaries run on any GPU of the same major version and an equal or higher minor.
python -m pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"
python -m pip install "numpy>=1.24,<2"
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "torch does not see the GPU"
major, minor = torch.cuda.get_device_capability(0)
archs = torch.cuda.get_arch_list()
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
      f"{torch.cuda.get_device_name(0)} (sm_{major}{minor}), wheel archs {archs}")
if not any(a == f"sm_{major}{m}" for a in archs for m in range(minor + 1)):
    raise SystemExit(f"this torch wheel has no kernels that run on sm_{major}{minor}")
x = torch.randn(256, 256, device="cuda")
(x @ x).sum().item()
print("torch GPU check OK")
EOF

# Compile the CUDA extensions against the system toolkit. MAX_JOBS keeps nvcc
# within the Orin's memory.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export MAX_JOBS="${MAX_JOBS:-4}"
python -m pip install -e . --no-build-isolation

echo "Done. Activate the environment with: source $VENV/bin/activate"
