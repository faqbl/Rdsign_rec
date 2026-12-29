"""Label Studio ML Backend wrapping YOLO-OBB (detection) + PP-OCRv5 (recognition)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse

from src.ls_bridge.converters import (
    make_ls_task_payload,
    regions_to_ls_results,
)
from src.pipeline.e2e import SceneTextE2EPipeline, resolve_active_model_config

logger = logging.getLogger(__name__)


def _resolve_image_path(image_url: str, local_files_root: str) -> str:
    """Resolve Label Studio `/data/local-files/?d=...` URI to a mounted container path."""
    if image_url.startswith("/data/local-files/?d="):
        rel = image_url.split("?d=", 1)[1].lstrip("/")
        candidate = Path(local_files_root) / rel
        if candidate.exists():
            return str(candidate)
    if Path(image_url).exists():
        return image_url
    try:
        from label_studio_tools.core.utils.io import get_local_path

        return get_local_path(image_url)
    except Exception as exc:  # pragma: no cover
        raise FileNotFoundError(f"Unable to resolve task image URI: {image_url}") from exc


class SceneTextMLBackend(LabelStudioMLBase):
    """End-to-end pre-annotation backend: YOLO-OBB annotates polygons, PP-OCRv5 reads text."""

    def setup(self) -> None:
        meta_path = os.getenv("ACTIVE_MODEL_META", "/workspace/runs/active_model.json")
        self.local_files_root = os.getenv("LOCAL_FILES_ROOT", "/label-studio/files")
        self._meta_path = meta_path
        self._loaded_version: str | None = None
        self.pipeline: SceneTextE2EPipeline | None = None
        self._load_or_reload_pipeline(force=True)

    def _load_or_reload_pipeline(self, force: bool = False) -> None:
        cfg = resolve_active_model_config(self._meta_path)
        version = cfg["model_version"]
        if not force and version == self._loaded_version and self.pipeline is not None:
            return
        logger.info("Loading E2E pipeline version=%s yolo=%s rec=%s", version, cfg["yolo_model_path"], cfg["ppocr_rec_model_dir"] or cfg["ppocr_rec_model_name"])
        self.pipeline = SceneTextE2EPipeline(
            yolo_model_path=cfg["yolo_model_path"],
            ppocr_rec_model_name=cfg["ppocr_rec_model_name"],
            ppocr_rec_model_dir=cfg["ppocr_rec_model_dir"],
            device=os.getenv("DEVICE", "cpu"),
            yolo_conf=float(os.getenv("YOLO_CONF", "0.25")),
            yolo_iou=float(os.getenv("YOLO_IOU", "0.45")),
            yolo_imgsz=int(os.getenv("YOLO_IMGSZ", "640")),
            rec_batch_size=int(os.getenv("REC_BATCH_SIZE", "8")),
        )
        self._loaded_version = version
        self.set("model_version", version)

    def predict(self, tasks: list[dict[str, Any]], context: dict[str, Any] | None = None, **kwargs: Any) -> ModelResponse:
        self._load_or_reload_pipeline(force=False)
        assert self.pipeline is not None

        predictions: list[dict[str, Any]] = []
        for task in tasks:
            image_ref = task.get("data", {}).get("image", "")
            img_path = _resolve_image_path(image_ref, self.local_files_root)
            pred = self.pipeline.predict_image(img_path)
            results = regions_to_ls_results(
                regions=pred.regions,
                image_width=pred.width,
                image_height=pred.height,
            )
            predictions.append(
                {
                    "model_version": self._loaded_version or "init",
                    "score": round(float(pred.image_confidence), 4),
                    "result": results,
                }
            )

        return ModelResponse(predictions=predictions)

    def fit(self, event: str, data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Lightweight hook: reload newly exported active weights after external training."""
        logger.info("Received fit event=%s; checking active model metadata for reload.", event)
        self._load_or_reload_pipeline(force=True)
        return {"status": "reloaded", "model_version": self._loaded_version}


__all__ = ["SceneTextMLBackend", "make_ls_task_payload"]
