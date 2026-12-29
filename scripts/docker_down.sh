#!/usr/bin/env bash
set -euo pipefail

docker rm -f scenetext-gradio-user scenetext-gradio-admin scenetext-gradio scenetext-ml-backend scenetext-label-studio >/dev/null 2>&1 || true
echo "Stopped Gradio (user/admin), Label Studio, and ML Backend containers (data/ and runs/ preserved)."
