#!/usr/bin/env bash
# Build and install the tiny-cuda-nn PyTorch bindings (fp32) into ./venv.
#
# Usage: bash scripts/install/install_tcnn.sh [BUILD_DIR]
#   TCNN_CUDA_ARCHITECTURES=<sm>  target architecture (default 80, the A100)
#   MAX_JOBS=<n>                  parallel compile jobs (default 16)
#
# The venv's torch is built for CUDA 13.0 and requires C++20, so the
# extension is compiled with the CUDA 13.0 nvcc, nvvm, crt and CCCL wheels
# (a toolkit of another major version is rejected by torch's extension
# builder), assembled into a CUDA home under BUILD_DIR. Three changes to
# tiny-cuda-nn's bindings/torch/setup.py and flags are needed with this
# stack: packaging.version in place of pkg_resources (removed in setuptools
# 81), the C++20 standard, and, for nvcc, fmt 9's constexpr and consteval
# switches (fmt disables constexpr under nvcc, which C++20 then rejects).
# The fp32 build matches the reference repository (TCNN_HALF_PRECISION=0).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${1:-$REPO/outputs/build/tcnn}"
cd "$REPO"

venv/bin/pip install "nvidia-cuda-nvcc==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-crt==13.0.*" \
    "nvidia-cuda-cccl==13.0.*" ninja wheel packaging

TOOLKIT="$(venv/bin/python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], "cu13"))')"
HOME_DIR="$BUILD/cuda13"
mkdir -p "$HOME_DIR/lib64"
ln -sfn "$TOOLKIT/bin" "$HOME_DIR/bin"
ln -sfn "$TOOLKIT/include" "$HOME_DIR/include"
ln -sfn "$TOOLKIT/nvvm" "$HOME_DIR/nvvm"
for library in "$TOOLKIT"/lib/*; do ln -sfn "$library" "$HOME_DIR/lib64/$(basename "$library")"; done
ln -sfn "$TOOLKIT/lib/libcudart.so.13" "$HOME_DIR/lib64/libcudart.so"
ln -sfn /usr/lib/x86_64-linux-gnu/libcuda.so "$HOME_DIR/lib64/libcuda.so"

SOURCE="$BUILD/tiny-cuda-nn"
if [ ! -d "$SOURCE" ]; then
    git clone --recursive https://github.com/NVlabs/tiny-cuda-nn "$SOURCE"
fi
SETUP="$SOURCE/bindings/torch/setup.py"
sed -i 's/^from pkg_resources import parse_version/from packaging.version import parse as parse_version/' "$SETUP"
sed -i 's/^cpp_standard = 17$/cpp_standard = 20/; s/^\t\t\tcpp_standard = 17$/\t\t\tcpp_standard = 20/' "$SETUP"

export CUDA_HOME="$HOME_DIR"
export PATH="$HOME_DIR/bin:$PATH"
export CPATH="$HOME_DIR/include/cccl:$HOME_DIR/include"
export LIBRARY_PATH="$HOME_DIR/lib64"
export NVCC_APPEND_FLAGS="-I$HOME_DIR/include/cccl -DFMT_CONSTEVAL= -DFMT_USE_CONSTEXPR=1"
export TCNN_CUDA_ARCHITECTURES="${TCNN_CUDA_ARCHITECTURES:-80}"
export TCNN_HALF_PRECISION=0
export MAX_JOBS="${MAX_JOBS:-16}"
venv/bin/pip install --no-build-isolation "$SOURCE/bindings/torch"
venv/bin/python -c "import tinycudann as t; n = t.Network(16, 1, {\"otype\": \"CutlassMLP\", \"activation\": \"ReLU\", \"output_activation\": \"None\", \"n_neurons\": 64, \"n_hidden_layers\": 2}); assert str(n.native_tcnn_module.param_precision()) == \"Precision.Fp32\", \"tiny-cuda-nn was built in half precision\"; print(\"tinycudann fp32\", t.__file__)"
