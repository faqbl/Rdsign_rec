"""WSGI entry point for Label Studio ML Backend (`gunicorn _wsgi:app`)."""

from __future__ import annotations

import logging
import os

from label_studio_ml.api import init_app

from model import SceneTextMLBackend

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

app = init_app(
    model_class=SceneTextMLBackend,
    model_dir=os.getenv("MODEL_DIR", "/workspace/runs/active"),
)
