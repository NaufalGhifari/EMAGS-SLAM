#!/usr/bin/env bash
set -euo pipefail

# Build all 3 CUDA extensions for EMAGS-SLAM (works in Docker, Conda, or Google Colab).
# Override target GPU architectures via: TORCH_CUDA_ARCH_LIST="8.6" bash setup.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Prefer conda env's nvcc/CUDA toolkit if installed (avoids host CUDA mismatch on Colab)
if [ -z "${CUDA_HOME:-}" ] && [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/nvcc" ]; then
  export CUDA_HOME="${CONDA_PREFIX}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi

# CUDA 12.1 nvcc requires GCC <= 12; auto-select g++-12 if host g++ is >= 13 (e.g. Ubuntu 24.04 / Colab)
if [ -z "${CUDAHOSTCXX:-}" ]; then
  GXX_MAJOR="$(g++ -dumpversion 2>/dev/null | cut -d. -f1 || echo 0)"
  if [ "${GXX_MAJOR}" -gt 12 ] && command -v g++-12 >/dev/null 2>&1; then
    export CC="$(command -v gcc-12)"
    export CXX="$(command -v g++-12)"
    export CUDAHOSTCXX="${CXX}"
    echo "[setup.sh] Using host compiler ${CUDAHOSTCXX} (required for CUDA 12.1)"
  fi
fi

if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  TORCH_CUDA_ARCH_LIST="$(python -c '
import torch
if torch.cuda.is_available():
    maj, min_ = torch.cuda.get_device_capability(0)
    print(f"{maj}.{min_}")
else:
    print("7.5;8.0;8.6;8.9")
')"
fi

export TORCH_CUDA_ARCH_LIST
echo "[setup.sh] Building CUDA extensions for TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

for ext_dir in \
  "thirdparty/simple-knn" \
  "thirdparty/diff-gaussian-rasterization-w-pose" \
  "thirdparty/diff-eig"; do
  echo "[setup.sh] Installing ${ext_dir}..."
  pip install "${REPO_ROOT}/${ext_dir}" -v --no-build-isolation --force-reinstall --no-deps
done

if command -v evo_config >/dev/null 2>&1; then
  evo_config set plot_backend Agg >/dev/null 2>&1 || true
fi

echo "[setup.sh] Done."
