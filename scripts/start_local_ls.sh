#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$REPO_ROOT/.env"
  set +a
fi

LS_BIN="/home/r/miniconda3/envs/labelstudio/bin/label-studio"
LS_PORT="${LABEL_STUDIO_PORT:-8083}"
LS_DATA_DIR="$REPO_ROOT/data/ls_data"
mkdir -p "$LS_DATA_DIR"

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$REPO_ROOT/data"
export LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK=true
export ML_BLOCK_LOCAL_IP=false
export USE_DEFAULT_BANNED_SUBNETS=false
export ML_TIMEOUT_PREDICT=120
export ML_TIMEOUT_HEALTH=5

exec "$LS_BIN" start \
  --host 127.0.0.1 \
  --port "$LS_PORT" \
  --no-browser \
  --username "${LABEL_STUDIO_USERNAME:-admin@scenetext.local}" \
  --password "${LABEL_STUDIO_PASSWORD:-change_me}" \
  --user-token "${LABEL_STUDIO_API_KEY:-}" \
  --data-dir "$LS_DATA_DIR"
