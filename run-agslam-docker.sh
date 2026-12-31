#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$HOME/data}"
CONTAINER_NAME="${CONTAINER_NAME:-agslam}"
VNC_PASSWORD="${VNC_PASSWORD:-agslam}"
HTTP_PASSWORD="${HTTP_PASSWORD:-agslam}"

# Prefer locally built emags-slam:latest if present; otherwise fall back to wen3d/agslam:latest
if [ -z "${IMAGE_NAME:-}" ]; then
	if docker image inspect emags-slam:latest >/dev/null 2>&1; then
		IMAGE_NAME="emags-slam:latest"
	else
		IMAGE_NAME="wen3d/agslam:latest"
	fi
fi

mkdir -p "$DATA_DIR"

echo "[run-agslam-docker] Starting container '${CONTAINER_NAME}' from image '${IMAGE_NAME}'"
echo "[run-agslam-docker] Mounting ${REPO_DIR} -> /workspace/EMAGS-SLAM (outside /root to preserve host ownership)"

docker run -it --gpus=all \
	--name "$CONTAINER_NAME" \
	-e NVIDIA_VISIBLE_DEVICES=all \
	-e NVIDIA_DRIVER_CAPABILITIES=all \
	-e OPENAI_API_KEY="${OPENAI_API_KEY:-}" \
	--cpus=10 --memory=12g --shm-size=4g \
	-v "$DATA_DIR:/data" \
	-v "$REPO_DIR:/workspace/EMAGS-SLAM" \
	-w /workspace/EMAGS-SLAM \
	--cap-add=SYS_ADMIN --device /dev/fuse \
	-p 127.0.0.1:5461:80 -p 127.0.0.1:5462:5900 -p 127.0.0.1:5463:22 \
	-e VNC_PASSWORD="$VNC_PASSWORD" -e HTTP_PASSWORD="$HTTP_PASSWORD" \
	"$IMAGE_NAME"
