#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$REPO_ROOT/.env"
  set +a
fi

PY_BIN="/home/r/miniconda3/envs/labelstudio/bin/python"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export PYTHONPATH="$REPO_ROOT"
export ML_BACKEND_HOST="${ML_BACKEND_HOST:-127.0.0.1}"
export ML_BACKEND_PORT="${ML_BACKEND_PORT:-9091}"
export ACTIVE_MODEL_META="${ACTIVE_MODEL_META:-$REPO_ROOT/runs/active_model.json}"
export LOCAL_FILES_ROOT="${LOCAL_FILES_ROOT:-$REPO_ROOT/data}"
export DEVICE="${DEVICE:-cuda:0}"
export YOLO_CONF="${YOLO_CONF:-0.25}"
export YOLO_IOU="${YOLO_IOU:-0.45}"
export YOLO_IMGSZ="${YOLO_IMGSZ:-640}"
export REC_BATCH_SIZE="${REC_BATCH_SIZE:-8}"

exec "$PY_BIN" "$REPO_ROOT/labelstudio/ml_backend/server.py"
