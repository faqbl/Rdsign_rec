"""FastAPI-based Label Studio ML Backend server for local conda deployment.

Implements the Label Studio 1.x ML Backend REST protocol (`/health`, `/setup`,
`/predict`, `/versions`, `/validate`, `/webhook`, `/train`) without requiring
Flask 1.1.2 (which conflicts with Jinja2 3.1+ in modern environments).

Automatically hot-reloads the underlying `SceneTextE2EPipeline` whenever
`runs/active_model.json` changes version or target weights.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ls_bridge.converters import regions_to_ls_results
from src.pipeline.e2e import SceneTextE2EPipeline, resolve_active_model_config

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("scenetext.ml_backend")


def _resolve_image_path(image_url: str, local_files_root: str) -> str:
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
    except Exception as exc:
        raise FileNotFoundError(f"Unable to resolve task image URI: {image_url}") from exc


def _cfg_signature(cfg: dict[str, Any], meta_path: str) -> str:
    meta_bytes = b""
    mp = Path(meta_path)
    if mp.exists():
        meta_bytes = mp.read_bytes()
    payload = f"{cfg.get('model_version')}|{cfg.get('yolo_model_path')}|{cfg.get('ppocr_rec_model_name')}|{cfg.get('ppocr_rec_model_dir')}|".encode("utf-8") + meta_bytes
    return hashlib.sha256(payload).hexdigest()


class HotReloadMLService:
    """Thread-safe wrapper managing live hot-reloads from `runs/active_model.json`."""

    def __init__(self) -> None:
        self.meta_path = os.getenv("ACTIVE_MODEL_META", str(REPO_ROOT / "runs" / "active_model.json"))
        self.local_files_root = os.getenv("LOCAL_FILES_ROOT", str(REPO_ROOT / "data"))
        self.device = os.getenv("DEVICE", "cuda:0")
        self.yolo_conf = float(os.getenv("YOLO_CONF", "0.25"))
        self.yolo_iou = float(os.getenv("YOLO_IOU", "0.45"))
        self.yolo_imgsz = int(os.getenv("YOLO_IMGSZ", "640"))
        self.rec_batch_size = int(os.getenv("REC_BATCH_SIZE", "8"))

        self._lock = threading.Lock()
        self._pipeline: SceneTextE2EPipeline | None = None
        self._loaded_version: str = "init"
        self._loaded_sig: str = ""
        self._seen_versions: list[str] = []

    def configured_version(self) -> str:
        try:
            return str(resolve_active_model_config(self.meta_path).get("model_version", "init"))
        except Exception:
            return self._loaded_version

    def ensure_loaded(self, force: bool = False) -> tuple[SceneTextE2EPipeline, str]:
        cfg = resolve_active_model_config(self.meta_path)
        sig = _cfg_signature(cfg, self.meta_path)
        version = str(cfg["model_version"])

        if not force and self._pipeline is not None and sig == self._loaded_sig:
            return self._pipeline, self._loaded_version

        with self._lock:
            # Double-check after acquiring lock
            cfg = resolve_active_model_config(self.meta_path)
            sig = _cfg_signature(cfg, self.meta_path)
            version = str(cfg["model_version"])
            if not force and self._pipeline is not None and sig == self._loaded_sig:
                return self._pipeline, self._loaded_version

            logger.info(
                "Loading E2E pipeline version=%s det=%s rec=%s device=%s",
                version,
                cfg["yolo_model_path"],
                cfg["ppocr_rec_model_dir"] or cfg["ppocr_rec_model_name"],
                self.device,
            )
            pipe = SceneTextE2EPipeline(
                yolo_model_path=cfg["yolo_model_path"],
                ppocr_rec_model_name=cfg["ppocr_rec_model_name"],
                ppocr_rec_model_dir=cfg["ppocr_rec_model_dir"],
                device=self.device,
                yolo_conf=self.yolo_conf,
                yolo_iou=self.yolo_iou,
                yolo_imgsz=self.yolo_imgsz,
                rec_batch_size=self.rec_batch_size,
                model_version=version,
            )
            self._pipeline = pipe
            self._loaded_version = version
            self._loaded_sig = sig
            if version not in self._seen_versions:
                self._seen_versions.append(version)
            return pipe, version

    def predict_tasks(self, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pipe, version = self.ensure_loaded(force=False)
        predictions: list[dict[str, Any]] = []
        with self._lock:
            for task in tasks:
                image_ref = str(task.get("data", {}).get("image", ""))
                img_path = _resolve_image_path(image_ref, self.local_files_root)
                pred = pipe.predict_image(img_path)
                results = regions_to_ls_results(
                    regions=pred.regions,
                    image_width=pred.width,
                    image_height=pred.height,
                )
                predictions.append(
                    {
                        "model_version": version,
                        "score": round(float(pred.image_confidence), 4),
                        "result": results,
                    }
                )
        return predictions


SERVICE = HotReloadMLService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    SERVICE.ensure_loaded(force=True)
    yield


app = FastAPI(title="SceneText Label Studio ML Backend", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "UP",
        "model_version": SERVICE._loaded_version,
        "configured_version": SERVICE.configured_version(),
        "device": SERVICE.device,
    }


@app.post("/setup")
async def setup(_request: Request) -> dict[str, Any]:
    _, version = SERVICE.ensure_loaded(force=False)
    return {"model_version": version}


@app.get("/versions")
async def versions() -> dict[str, Any]:
    configured = SERVICE.configured_version()
    known = list(SERVICE._seen_versions)
    if configured not in known:
        known.append(configured)
    return {"versions": known, "model_version": configured}


@app.post("/validate")
async def validate(_request: Request) -> dict[str, Any]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(request: Request) -> JSONResponse:
    body = await request.json()
    tasks = body.get("tasks", [])
    preds = SERVICE.predict_tasks(tasks)
    return JSONResponse({"results": preds})


@app.post("/webhook")
@app.post("/train")
async def reload_hook(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        body = {}
    action = body.get("action") or body.get("event") or "manual_reload"
    _, version = SERVICE.ensure_loaded(force=True)
    logger.info("Reloaded ML backend on event=%s -> version=%s", action, version)
    return {"status": "reloaded", "model_version": version, "event": action}


@app.post("/duplicate_model")
async def duplicate_model() -> dict[str, Any]:
    return {"status": "ok", "model_version": SERVICE._loaded_version}


@app.post("/delete")
async def delete_model() -> dict[str, Any]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("ML_BACKEND_HOST", "127.0.0.1")
    port = int(os.getenv("ML_BACKEND_PORT", "9091"))
    uvicorn.run(app, host=host, port=port, log_level=os.getenv("LOG_LEVEL", "info").lower())
