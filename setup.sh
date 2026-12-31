#!/usr/bin/env bash
set -euo pipefail

# Build all 3 CUDA extensions for EMAGS-SLAM (works in Docker, Conda, or Google Colab).
# Override target GPU architectures via: TORCH_CUDA_ARCH_LIST="8.6" bash setup.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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
