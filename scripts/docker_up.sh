#!/usr/bin/env bash
set -euo pipefail

# Pure Docker launcher (works even when `docker compose` plugin is not installed).
# Usage: bash scripts/docker_up.sh [--gpu] [--skip-build]

USE_GPU=0
SKIP_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --gpu) USE_GPU=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$REPO_ROOT/.env"
  set +a
fi

LABEL_STUDIO_PORT="${LABEL_STUDIO_PORT:-8080}"
ML_BACKEND_PORT="${ML_BACKEND_PORT:-9090}"
GRADIO_USER_PORT="${GRADIO_USER_PORT:-7860}"
GRADIO_ADMIN_PORT="${GRADIO_ADMIN_PORT:-7862}"
LABEL_STUDIO_USERNAME="${LABEL_STUDIO_USERNAME:-admin@example.com}"
LABEL_STUDIO_PASSWORD="${LABEL_STUDIO_PASSWORD:-change_me_please}"
LABEL_STUDIO_URL="${LABEL_STUDIO_URL:-http://label-studio:8080}"
LABEL_STUDIO_API_KEY="${LABEL_STUDIO_API_KEY:-}"
ADMIN_PASSWORD="${ADMIN_PASSWORD:-}"
DEVICE="${DEVICE:-cpu}"
if [[ "$USE_GPU" -eq 1 ]]; then
  DEVICE="cuda:0"
fi

NETWORK_NAME="scenetext-flywheel-net"
mkdir -p "$REPO_ROOT/data/ls_data" "$REPO_ROOT/data/raw" "$REPO_ROOT/data/feedback_queue" "$REPO_ROOT/runs"

docker network inspect "$NETWORK_NAME" >/dev/null 2>&1 || docker network create "$NETWORK_NAME"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  docker build -f "$REPO_ROOT/docker/Dockerfile.ml_backend" -t scenetext-ml-backend:latest "$REPO_ROOT"
  docker build -f "$REPO_ROOT/docker/Dockerfile.gradio" -t scenetext-gradio:latest "$REPO_ROOT"
fi

docker rm -f scenetext-label-studio scenetext-ml-backend scenetext-gradio-user scenetext-gradio-admin scenetext-gradio >/dev/null 2>&1 || true

docker run -d \
  --name scenetext-label-studio \
  --network "$NETWORK_NAME" \
  --network-alias label-studio \
  --restart unless-stopped \
  -p "${LABEL_STUDIO_PORT}:8080" \
  -e LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
  -e LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files \
  -e "LABEL_STUDIO_USERNAME=${LABEL_STUDIO_USERNAME}" \
  -e "LABEL_STUDIO_PASSWORD=${LABEL_STUDIO_PASSWORD}" \
  -e ML_TIMEOUT_PREDICT=120 \
  -v "$REPO_ROOT/data/ls_data:/label-studio/data" \
  -v "$REPO_ROOT/data:/label-studio/files:ro" \
  heartexlabs/label-studio:latest

GPU_FLAGS=()
if [[ "$USE_GPU" -eq 1 ]]; then
  GPU_FLAGS=(--gpus all)
fi

docker run -d \
  --name scenetext-ml-backend \
  --network "$NETWORK_NAME" \
  --network-alias ml-backend \
  --restart unless-stopped \
  "${GPU_FLAGS[@]}" \
  -p "${ML_BACKEND_PORT}:9090" \
  -e LOG_LEVEL=INFO \
  -e WORKERS=1 \
  -e THREADS=4 \
  -e PYTHONPATH=/workspace \
  -e MODEL_DIR=/workspace/runs/active \
  -e "LABEL_STUDIO_URL=${LABEL_STUDIO_URL}" \
  -e "LABEL_STUDIO_API_KEY=${LABEL_STUDIO_API_KEY}" \
  -e LOCAL_FILES_ROOT=/label-studio/files \
  -e "DEVICE=${DEVICE}" \
  -e "YOLO_CONF=${YOLO_CONF:-0.25}" \
  -e "YOLO_IOU=${YOLO_IOU:-0.45}" \
  -e "YOLO_IMGSZ=${YOLO_IMGSZ:-640}" \
  -e "REC_BATCH_SIZE=${REC_BATCH_SIZE:-8}" \
  -v "$REPO_ROOT/src:/workspace/src:ro" \
  -v "$REPO_ROOT/configs:/workspace/configs:ro" \
  -v "$REPO_ROOT/labelstudio:/workspace/labelstudio:ro" \
  -v "$REPO_ROOT/data:/label-studio/files:ro" \
  -v "$REPO_ROOT/data:/workspace/data:ro" \
  -v "$REPO_ROOT/runs:/workspace/runs" \
  scenetext-ml-backend:latest

docker run -d \
  --name scenetext-gradio-user \
  --network "$NETWORK_NAME" \
  --network-alias gradio-user \
  --restart unless-stopped \
  "${GPU_FLAGS[@]}" \
  -p "${GRADIO_USER_PORT}:7860" \
  -e PYTHONPATH=/workspace \
  -e GRADIO_SERVER_NAME=0.0.0.0 \
  -e GRADIO_USER_PORT=7860 \
  -e NO_PROXY=127.0.0.1,localhost,label-studio \
  -e "LABEL_STUDIO_URL=${LABEL_STUDIO_URL}" \
  -e "LABEL_STUDIO_API_KEY=${LABEL_STUDIO_API_KEY}" \
  -e "DEVICE=${DEVICE}" \
  -e "YOLO_CONF=${YOLO_CONF:-0.25}" \
  -e "YOLO_IOU=${YOLO_IOU:-0.45}" \
  -e "YOLO_IMGSZ=${YOLO_IMGSZ:-640}" \
  -e "REC_BATCH_SIZE=${REC_BATCH_SIZE:-8}" \
  -v "$REPO_ROOT/src:/workspace/src:ro" \
  -v "$REPO_ROOT/configs:/workspace/configs:ro" \
  -v "$REPO_ROOT/labelstudio:/workspace/labelstudio:ro" \
  -v "$REPO_ROOT/app:/workspace/app:ro" \
  -v "$REPO_ROOT/data:/workspace/data" \
  -v "$REPO_ROOT/runs:/workspace/runs:ro" \
  -v "$HOME/weights:/root/weights:ro" \
  -v "$HOME/.paddlex:/root/.paddlex:ro" \
  scenetext-gradio:latest python3 app/user_app.py

docker run -d \
  --name scenetext-gradio-admin \
  --network "$NETWORK_NAME" \
  --network-alias gradio-admin \
  --restart unless-stopped \
  "${GPU_FLAGS[@]}" \
  -p "${GRADIO_ADMIN_PORT}:7862" \
  -e PYTHONPATH=/workspace \
  -e GRADIO_SERVER_NAME=0.0.0.0 \
  -e GRADIO_ADMIN_PORT=7862 \
  -e NO_PROXY=127.0.0.1,localhost,label-studio \
  -e "ADMIN_PASSWORD=${ADMIN_PASSWORD}" \
  -e "DEVICE=${DEVICE}" \
  -v "$REPO_ROOT/src:/workspace/src:ro" \
  -v "$REPO_ROOT/configs:/workspace/configs:ro" \
  -v "$REPO_ROOT/labelstudio:/workspace/labelstudio:ro" \
  -v "$REPO_ROOT/app:/workspace/app:ro" \
  -v "$REPO_ROOT/data:/workspace/data:ro" \
  -v "$REPO_ROOT/runs:/workspace/runs" \
  -v "$HOME/weights:/root/weights:ro" \
  -v "$HOME/.paddlex:/root/.paddlex:ro" \
  scenetext-gradio:latest python3 app/admin_app.py

echo "Label Studio running at: http://localhost:${LABEL_STUDIO_PORT}"
echo "ML Backend running at:   http://localhost:${ML_BACKEND_PORT}/health"
echo "Gradio User UI:          http://localhost:${GRADIO_USER_PORT}"
echo "Gradio Admin Console:    http://localhost:${GRADIO_ADMIN_PORT}"
