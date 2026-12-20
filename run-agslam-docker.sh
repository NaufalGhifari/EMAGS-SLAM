#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$HOME/data}"
CONTAINER_NAME="${CONTAINER_NAME:-agslam}"
VNC_PASSWORD="${VNC_PASSWORD:-agslam}"
HTTP_PASSWORD="${HTTP_PASSWORD:-agslam}"

mkdir -p "$DATA_DIR"

docker run -it --gpus=all \
	--name "$CONTAINER_NAME" \
	-e NVIDIA_VISIBLE_DEVICES=all \
	-e NVIDIA_DRIVER_CAPABILITIES=all \
	-e OPENAI_API_KEY="${OPENAI_API_KEY:-}" \
	--cpus=10 --memory=12g --shm-size=4g \
	-v "$DATA_DIR:/data" \
	-v "$REPO_DIR:/root/EMAGS-SLAM" \
	-w /root/EMAGS-SLAM \
	--cap-add=SYS_ADMIN --device /dev/fuse \
	-p 127.0.0.1:5461:80 -p 127.0.0.1:5462:5900 -p 127.0.0.1:5463:22 \
	-e VNC_PASSWORD="$VNC_PASSWORD" -e HTTP_PASSWORD="$HTTP_PASSWORD" \
	wen3d/agslam:latest

