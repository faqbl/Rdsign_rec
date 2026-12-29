"""Shared UI helpers for separated Gradio User and Admin apps."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_dotenv_if_present() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv_if_present()

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from src.common import TextRegion
from src.feedback.queue import FeedbackQueue
from src.pipeline.e2e import SceneTextE2EPipeline, resolve_active_model_config
from src.registry.model_registry import (
    DEFAULT_ACTIVE_META_PATH,
    DEFAULT_REGISTRY_PATH,
    discover_local_models,
    get_version,
    load_registry,
)

LABEL_COLORS = {
    "horizontal": (46, 204, 113),
    "vertical": (52, 152, 219),
    "curved": (230, 126, 34),
    "ignore": (149, 165, 166),
}

COMMON_CSS = """
.kpi-card {
  border: 1px solid rgba(128, 128, 128, 0.25);
  border-radius: 10px;
  padding: 12px 14px;
  background: rgba(248, 250, 252, 0.7);
}
.status-pill {
  font-family: monospace;
  font-size: 0.92rem;
}
"""

FEEDBACK_QUEUE = FeedbackQueue(REPO_ROOT / "data" / "feedback_queue")
REGISTRY_PATH = REPO_ROOT / DEFAULT_REGISTRY_PATH
ACTIVE_META_PATH = REPO_ROOT / DEFAULT_ACTIVE_META_PATH
_PIPELINE_CACHE: dict[str, Any] = {"version": None, "instance": None, "error": None}


def reset_pipeline_cache() -> None:
    _PIPELINE_CACHE.update({"version": None, "instance": None, "error": None})


def load_font(size: int = 16) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_regions(image_path: str, regions: list[TextRegion]) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font(size=max(14, int(min(img.size) * 0.024)))

    for idx, reg in enumerate(regions, start=1):
        color = LABEL_COLORS.get(reg.label, (46, 204, 113))
        pts = [(float(p[0]), float(p[1])) for p in reg.points]
        if len(pts) >= 3:
            draw.polygon(pts, outline=color + (255,), fill=color + (42,))
            for i in range(len(pts)):
                draw.line([pts[i], pts[(i + 1) % len(pts)]], fill=color + (255,), width=3)
            tx, ty = pts[0]
            tag = f"#{idx} {reg.text[:18]}"
            bbox = draw.textbbox((tx, max(0, ty - 22)), tag, font=font)
            draw.rectangle([bbox[0] - 2, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2], fill=color + (225,))
            draw.text((tx, max(0, ty - 22)), tag, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def get_live_pipeline() -> tuple[SceneTextE2EPipeline | None, dict[str, Any], str]:
    discover_local_models(REPO_ROOT / "runs", REGISTRY_PATH)
    reg = load_registry(REGISTRY_PATH)
    active_id = reg.get("active_version_id", "pretrained-v0")
    cfg = resolve_active_model_config(ACTIVE_META_PATH)
    target_version = cfg.get("model_version") or active_id

    if _PIPELINE_CACHE["instance"] is not None and _PIPELINE_CACHE["version"] == target_version:
        return _PIPELINE_CACHE["instance"], cfg, ""

    try:
        pipe = SceneTextE2EPipeline(
            yolo_model_path=cfg["yolo_model_path"],
            ppocr_rec_model_name=cfg["ppocr_rec_model_name"],
            ppocr_rec_model_dir=cfg["ppocr_rec_model_dir"],
            device=os.getenv("DEVICE", "cpu"),
            yolo_conf=float(os.getenv("YOLO_CONF", "0.25")),
            yolo_iou=float(os.getenv("YOLO_IOU", "0.45")),
            yolo_imgsz=int(os.getenv("YOLO_IMGSZ", "640")),
            rec_batch_size=int(os.getenv("REC_BATCH_SIZE", "8")),
            model_version=target_version,
        )
        _PIPELINE_CACHE.update({"version": target_version, "instance": pipe, "error": None})
        return pipe, cfg, ""
    except Exception as exc:
        err = f"推理引擎加载失败（请确认已安装 ultralytics / paddlepaddle / paddleocr 及对应权重）：{exc}"
        _PIPELINE_CACHE.update({"version": None, "instance": None, "error": err})
        return None, cfg, err


def list_sample_images(limit: int = 30) -> list[str]:
    """Only expose the staged self-collected review images (never external raw data or test set)."""
    candidates = [
        REPO_ROOT / "data" / "staging" / "unlabeled_30" / "images",
        REPO_ROOT / "data" / "staging" / "unlabeled_10" / "images",
        REPO_ROOT / "data" / "staging" / "unlabeled_20" / "images",
    ]
    staged_dir = next((d for d in candidates if d.exists()), None)
    if staged_dir is None:
        return []
    found: list[str] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for p in sorted(staged_dir.glob(ext)):
            found.append(p.as_posix())
            if len(found) >= limit:
                return found
    return found


def active_model_badge() -> str:
    reg = load_registry(REGISTRY_PATH)
    active_id = reg.get("active_version_id", "pretrained-v0")
    entry = get_version(active_id, REGISTRY_PATH) or {}
    return (
        f"**当前服务模型**: `{active_id}` "
        f"| **类型**: `{entry.get('family', 'pretrained')}` "
        f"| **后端**: `{entry.get('backend', 'ultralytics_pt')}`"
    )


def make_blocks(title: str) -> tuple[gr.Blocks, dict[str, Any]]:
    gradio_major = int(str(getattr(gr, "__version__", "5")).split(".")[0] or 5)
    blocks_kwargs: dict[str, Any] = {"title": title}
    launch_extras: dict[str, Any] = {}
    if gradio_major < 6:
        blocks_kwargs["theme"] = gr.themes.Soft()
        blocks_kwargs["css"] = COMMON_CSS
    else:
        launch_extras["theme"] = gr.themes.Soft()
        launch_extras["css"] = COMMON_CSS
    return gr.Blocks(**blocks_kwargs), launch_extras
