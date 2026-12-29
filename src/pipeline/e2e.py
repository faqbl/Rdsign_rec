"""End-to-end scene-text inference engine: YOLO-OBB (detect/annotate) -> PP-OCRv5 (recognize)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.common import (
    TextRegion,
    clamp_points,
    classify_region_geometry,
    crop_quad,
    order_quad_clockwise,
)


@dataclass
class ImagePrediction:
    image_path: str
    width: int
    height: int
    regions: list[TextRegion] = field(default_factory=list)
    image_confidence: float = 0.0
    model_version: str = "init"


def resolve_active_model_config(meta_path: str | Path = "runs/active_model.json") -> dict[str, Any]:
    """Resolve currently active YOLO-OBB + PP-OCRv5 model pointers (env overrides meta file)."""
    meta: dict[str, Any] = {}
    p = Path(meta_path)
    if p.exists():
        meta = json.loads(p.read_text(encoding="utf-8"))

    yolo_env = os.getenv("YOLO_MODEL_PATH", "")
    yolo_path = yolo_env if (yolo_env and Path(yolo_env).exists()) else meta.get("yolo_model_path", "yolo11n-obb.pt")
    if not Path(yolo_path).exists() and yolo_env:
        # Allow Ultralytics auto-download name fallback when active best weight does not exist yet
        yolo_path = meta.get("yolo_model_path", "yolo11n-obb.pt")

    rec_dir_env = os.getenv("PPOCR_REC_MODEL_DIR", "")
    rec_dir = rec_dir_env or meta.get("ppocr_rec_model_dir") or None
    if rec_dir and not Path(rec_dir).exists():
        rec_dir = None

    return {
        "model_version": os.getenv("MODEL_VERSION") or meta.get("model_version", "init-pretrained"),
        "yolo_model_path": yolo_path,
        "ppocr_rec_model_name": os.getenv("PPOCR_REC_MODEL_NAME") or meta.get("ppocr_rec_model_name", "PP-OCRv5_mobile_rec"),
        "ppocr_rec_model_dir": rec_dir,
    }


def _parse_ppocr_rec_result(raw_item: Any) -> tuple[str, float]:
    """Normalize PaddleOCR 3.x TextRecognition / 2.x PaddleOCR outputs to (text, score)."""
    if isinstance(raw_item, dict):
        return str(raw_item.get("rec_text", raw_item.get("text", ""))), float(raw_item.get("rec_score", raw_item.get("score", 0.0)))
    if hasattr(raw_item, "get"):
        return str(raw_item.get("rec_text", "")), float(raw_item.get("rec_score", 0.0))
    if isinstance(raw_item, (list, tuple)):
        if len(raw_item) == 2 and isinstance(raw_item[0], str):
            return raw_item[0], float(raw_item[1])
        if len(raw_item) == 1:
            return _parse_ppocr_rec_result(raw_item[0])
    return "", 0.0


class SceneTextE2EPipeline:
    """Detect rotated text lines with YOLO-OBB, warp crops, and recognize via PP-OCRv5."""

    def __init__(
        self,
        yolo_model_path: str = "yolo11n-obb.pt",
        ppocr_rec_model_name: str = "PP-OCRv5_mobile_rec",
        ppocr_rec_model_dir: str | None = None,
        device: str = "cpu",
        yolo_conf: float = 0.25,
        yolo_iou: float = 0.45,
        yolo_imgsz: int = 640,
        rec_batch_size: int = 8,
        crop_padding_ratio: float = 0.05,
        auto_rotate_vertical: bool = True,
        vertical_hw_ratio: float = 1.5,
        model_version: str = "init",
    ) -> None:
        self.yolo_model_path = yolo_model_path
        self.ppocr_rec_model_name = ppocr_rec_model_name
        self.ppocr_rec_model_dir = ppocr_rec_model_dir
        self.device = device
        self.yolo_conf = yolo_conf
        self.yolo_iou = yolo_iou
        self.yolo_imgsz = yolo_imgsz
        self.rec_batch_size = rec_batch_size
        self.crop_padding_ratio = crop_padding_ratio
        self.auto_rotate_vertical = auto_rotate_vertical
        self.vertical_hw_ratio = vertical_hw_ratio
        self.model_version = model_version

        self._yolo = self._init_yolo()
        self._rec, self._rec_api_v3 = self._init_ppocr_rec()

    def _init_yolo(self) -> Any:
        # Support PaddleX/PaddleOCR TextDetection directory when backend uses pure PP-OCR cache
        yp = Path(self.yolo_model_path)
        if yp.is_dir() and ((yp / "inference.json").exists() or (yp / "inference.pdmodel").exists()):
            from paddleocr import TextDetection

            use_gpu = self.device.startswith("cuda") or self.device.startswith("gpu") or self.device == "0"
            paddle_device = "gpu:0" if use_gpu else "cpu"
            self._det_is_paddle = True
            return TextDetection(model_name=yp.name, model_dir=str(yp), device=paddle_device)

        from ultralytics import YOLO

        self._det_is_paddle = False
        # Explicitly pass task="obb" when loading exported ONNX/quantized artifacts
        if str(self.yolo_model_path).lower().endswith(".onnx"):
            return YOLO(self.yolo_model_path, task="obb")
        return YOLO(self.yolo_model_path)

    def _init_ppocr_rec(self) -> tuple[Any, bool]:
        use_gpu = self.device.startswith("cuda") or self.device.startswith("gpu") or self.device == "0"
        paddle_device = "gpu:0" if use_gpu else "cpu"
        try:
            # PaddleOCR 3.x official API (supports PP-OCRv5_mobile_rec)
            from paddleocr import TextRecognition

            kwargs: dict[str, Any] = {"model_name": self.ppocr_rec_model_name, "device": paddle_device}
            if self.ppocr_rec_model_dir:
                kwargs["model_dir"] = self.ppocr_rec_model_dir
            return TextRecognition(**kwargs), True
        except (ImportError, TypeError):
            # Fallback for PaddleOCR 2.x installations
            from paddleocr import PaddleOCR

            kwargs2: dict[str, Any] = {"use_angle_cls": False, "lang": "ch", "use_gpu": use_gpu, "show_log": False}
            if self.ppocr_rec_model_dir:
                kwargs2["rec_model_dir"] = self.ppocr_rec_model_dir
            return PaddleOCR(**kwargs2), False

    def detect_obb(self, image_bgr: Any) -> list[tuple[list[list[float]], float]]:
        """Run YOLO-OBB (or HBB fallback / cached PaddleOCR TextDetection directory)."""
        h, w = image_bgr.shape[:2]
        boxes_out: list[tuple[list[list[float]], float]] = []

        if getattr(self, "_det_is_paddle", False):
            preds = list(self._yolo.predict(input=image_bgr, batch_size=1))
            if preds:
                raw = preds[0]
                polys = raw.get("dt_polys", []) if hasattr(raw, "get") else []
                scores = raw.get("dt_scores", []) if hasattr(raw, "get") else []
                for idx, poly in enumerate(polys):
                    pts = [[float(p[0]), float(p[1])] for p in poly]
                    pts = clamp_points(pts, w, h)
                    conf = float(scores[idx]) if idx < len(scores) else 0.9
                    if len(pts) >= 3:
                        boxes_out.append((pts, conf))
            boxes_out.sort(key=lambda item: (round(item[0][0][1] / 16.0), item[0][0][0]))
            return boxes_out

        results = self._yolo.predict(
            source=image_bgr,
            conf=self.yolo_conf,
            iou=self.yolo_iou,
            imgsz=self.yolo_imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        res = results[0]

        if getattr(res, "obb", None) is not None and len(res.obb) > 0:
            polys = res.obb.xyxyxyxy.cpu().numpy()
            confs = res.obb.conf.cpu().numpy()
            for poly, conf in zip(polys, confs):
                pts = clamp_points(order_quad_clockwise(poly.tolist()), w, h)
                boxes_out.append((pts, float(conf)))
        elif getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), conf in zip(xyxy, confs):
                pts = clamp_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], w, h)
                boxes_out.append((pts, float(conf)))

        # Deterministic reading-order sort (top-to-bottom, left-to-right)
        boxes_out.sort(key=lambda item: (round(item[0][0][1] / 16.0), item[0][0][0]))
        return boxes_out

    def recognize_crops(self, crops: list[Any]) -> list[tuple[str, float]]:
        if not crops:
            return []
        outputs: list[tuple[str, float]] = []
        if self._rec_api_v3:
            for start in range(0, len(crops), self.rec_batch_size):
                batch = crops[start : start + self.rec_batch_size]
                preds = list(self._rec.predict(input=batch, batch_size=len(batch)))
                for p in preds:
                    outputs.append(_parse_ppocr_rec_result(p))
        else:
            for crop in crops:
                raw = self._rec.ocr(crop, det=False, cls=False)
                if raw and raw[0]:
                    outputs.append(_parse_ppocr_rec_result(raw[0][0]))
                else:
                    outputs.append(("", 0.0))
        return outputs

    def predict_image(self, image_path: str | Path) -> ImagePrediction:
        import cv2

        path_str = str(image_path)
        image_bgr = cv2.imread(path_str)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path_str}")
        h, w = image_bgr.shape[:2]

        dets = self.detect_obb(image_bgr)
        if not dets:
            return ImagePrediction(image_path=path_str, width=w, height=h, regions=[], image_confidence=0.0, model_version=self.model_version)

        crops = [
            crop_quad(
                image_bgr,
                pts,
                padding_ratio=self.crop_padding_ratio,
                auto_rotate_vertical=self.auto_rotate_vertical,
                vertical_hw_ratio=self.vertical_hw_ratio,
            )
            for pts, _ in dets
        ]
        recs = self.recognize_crops(crops)

        regions: list[TextRegion] = []
        joint_confs: list[float] = []
        for idx, ((pts, det_conf), (text, rec_conf)) in enumerate(zip(dets, recs)):
            label = classify_region_geometry(pts, ignore=False, vertical_aspect_ratio=self.vertical_hw_ratio)
            regions.append(
                TextRegion(
                    id=f"p_{idx:04d}",
                    points=pts,
                    text=text,
                    label=label,
                    ignore=False,
                    det_score=round(det_conf, 4),
                    rec_score=round(rec_conf, 4),
                    source="pred",
                )
            )
            joint_confs.append(det_conf * rec_conf)

        img_conf = float(sum(joint_confs) / len(joint_confs)) if joint_confs else 0.0
        return ImagePrediction(
            image_path=path_str,
            width=w,
            height=h,
            regions=regions,
            image_confidence=img_conf,
            model_version=self.model_version,
        )
