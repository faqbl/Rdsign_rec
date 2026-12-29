"""Persistent model version registry supporting evolution rounds, compressed variants, and rollback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common import save_json

DEFAULT_REGISTRY_PATH = Path("runs/model_registry.json")
DEFAULT_ACTIVE_META_PATH = Path("runs/active_model.json")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_size_mb(path_str: str | None) -> float | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_file():
        return round(p.stat().st_size / (1024 * 1024), 2)
    if p.is_dir():
        total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return round(total / (1024 * 1024), 2)
    return None


def _default_registry() -> dict[str, Any]:
    return {
        "active_version_id": "pretrained-v0",
        "previous_version_stack": [],
        "updated_at": _utc_now(),
        "det_versions": [],
        "rec_versions": [],
        "versions": [
            {
                "version_id": "pretrained-v0",
                "display_name": "预训练基线 (YOLO11n-OBB + PP-OCRv5_mobile_rec)",
                "family": "pretrained",
                "round": 0,
                "backend": "ultralytics_pt",
                "det_version_id": "det-yolo11n-obb-pretrained",
                "rec_version_id": "rec-ppocrv5-mobile-default",
                "yolo_model_path": "yolo11n-obb.pt",
                "ppocr_rec_model_name": "PP-OCRv5_mobile_rec",
                "ppocr_rec_model_dir": "",
                "size_mb": None,
                "sparsity_pct": 0.0,
                "metrics": {},
                "notes": "开源预训练基线，未经过路牌场景微调",
                "created_at": _utc_now(),
            }
        ],
    }


def _ensure_component_lists(reg: dict[str, Any]) -> dict[str, Any]:
    reg.setdefault("det_versions", [])
    reg.setdefault("rec_versions", [])
    reg.setdefault("versions", [])
    reg.setdefault("previous_version_stack", [])
    return reg


def register_det_version(entry: dict[str, Any], registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    reg = _ensure_component_lists(load_registry(registry_path))
    vid = str(entry["version_id"])
    payload = {
        "version_id": vid,
        "display_name": entry.get("display_name", vid),
        "family": entry.get("family", "evolution"),  # pretrained|evolution|onnx|quantized_fp16|quantized_int8|pruned
        "round": entry.get("round"),
        "backend": entry.get("backend", "ultralytics_pt"),
        "model_path": entry["model_path"],
        "size_mb": entry.get("size_mb") if entry.get("size_mb") is not None else _file_size_mb(entry.get("model_path")),
        "sparsity_pct": float(entry.get("sparsity_pct", 0.0)),
        "notes": str(entry.get("notes", "")),
        "created_at": entry.get("created_at") or _utc_now(),
    }
    reg["det_versions"] = [v for v in reg["det_versions"] if v["version_id"] != vid] + [payload]
    save_registry(reg, registry_path)
    return payload


def register_rec_version(entry: dict[str, Any], registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    reg = _ensure_component_lists(load_registry(registry_path))
    vid = str(entry["version_id"])
    payload = {
        "version_id": vid,
        "display_name": entry.get("display_name", vid),
        "family": entry.get("family", "evolution"),
        "round": entry.get("round"),
        "backend": entry.get("backend", "paddle_infer"),
        "model_name": entry.get("model_name", "PP-OCRv5_mobile_rec"),
        "model_dir": entry.get("model_dir", ""),
        "size_mb": entry.get("size_mb") if entry.get("size_mb") is not None else _file_size_mb(entry.get("model_dir")),
        "notes": str(entry.get("notes", "")),
        "created_at": entry.get("created_at") or _utc_now(),
    }
    reg["rec_versions"] = [v for v in reg["rec_versions"] if v["version_id"] != vid] + [payload]
    save_registry(reg, registry_path)
    return payload


def get_det_version(version_id: str, registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any] | None:
    reg = _ensure_component_lists(load_registry(registry_path))
    return next((v for v in reg["det_versions"] if v["version_id"] == version_id), None)


def get_rec_version(version_id: str, registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any] | None:
    reg = _ensure_component_lists(load_registry(registry_path))
    return next((v for v in reg["rec_versions"] if v["version_id"] == version_id), None)


def compose_e2e_version(
    e2e_version_id: str,
    det_version_id: str,
    rec_version_id: str,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    display_name: str | None = None,
    metrics: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Create or update an independent E2E model version pairing any det + rec versions."""
    det = get_det_version(det_version_id, registry_path)
    if det is None:
        raise KeyError(f"Detector version not found: {det_version_id}")
    rec = get_rec_version(rec_version_id, registry_path)
    if rec is None:
        raise KeyError(f"Recognizer version not found: {rec_version_id}")

    det_mb = det.get("size_mb") or 0.0
    rec_mb = rec.get("size_mb") or 0.0
    total_mb = round(det_mb + rec_mb, 2) if (det.get("size_mb") is not None or rec.get("size_mb") is not None) else None
    family = det.get("family", "evolution") if det.get("family") != "pretrained" else (
        rec.get("family", "pretrained")
    )
    entry = {
        "version_id": e2e_version_id,
        "display_name": display_name or f"E2E [{det_version_id} + {rec_version_id}]",
        "family": f"e2e:{family}",
        "round": det.get("round") if det.get("round") is not None else rec.get("round"),
        "backend": f"{det.get('backend', 'pt')}+{rec.get('backend', 'paddle')}",
        "det_version_id": det_version_id,
        "rec_version_id": rec_version_id,
        "yolo_model_path": det["model_path"],
        "ppocr_rec_model_name": rec.get("model_name", "PP-OCRv5_mobile_rec"),
        "ppocr_rec_model_dir": rec.get("model_dir", ""),
        "size_mb": total_mb,
        "sparsity_pct": float(det.get("sparsity_pct", 0.0)),
        "metrics": dict(metrics or {}),
        "notes": notes or f"Composed from det={det_version_id} + rec={rec_version_id}",
    }
    return register_version(entry, registry_path=registry_path)


def load_registry(registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    p = Path(registry_path)
    if not p.exists():
        reg = _default_registry()
        save_registry(reg, p)
        return reg
    return json.loads(p.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, Any], registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
    registry["updated_at"] = _utc_now()
    save_json(registry, registry_path)


def register_version(
    entry: dict[str, Any],
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    reg = load_registry(registry_path)
    vid = str(entry["version_id"])
    payload = {
        "version_id": vid,
        "display_name": entry.get("display_name", vid),
        "family": entry.get("family", "evolution"),  # pretrained|evolution|onnx|quantized_fp16|quantized_int8|pruned|e2e:*
        "round": entry.get("round"),
        "backend": entry.get("backend", "ultralytics_pt"),
        "det_version_id": entry.get("det_version_id", ""),
        "rec_version_id": entry.get("rec_version_id", ""),
        "yolo_model_path": entry.get("yolo_model_path", "yolo11n-obb.pt"),
        "ppocr_rec_model_name": entry.get("ppocr_rec_model_name", "PP-OCRv5_mobile_rec"),
        "ppocr_rec_model_dir": entry.get("ppocr_rec_model_dir", ""),
        "size_mb": entry.get("size_mb") if entry.get("size_mb") is not None else _file_size_mb(entry.get("yolo_model_path")),
        "sparsity_pct": float(entry.get("sparsity_pct", 0.0)),
        "metrics": dict(entry.get("metrics", {})),
        "eval_manifest": str(entry.get("eval_manifest", "")),
        "dataset_version": str(entry.get("dataset_version", "")),
        "train_config_sha256": str(entry.get("train_config_sha256", "")),
        "code_version": str(entry.get("code_version", "")),
        "notes": str(entry.get("notes", "")),
        "created_at": entry.get("created_at") or _utc_now(),
    }
    versions = [v for v in reg["versions"] if v["version_id"] != vid]
    versions.append(payload)
    reg["versions"] = versions
    save_registry(reg, registry_path)
    return payload


def discover_local_models(
    runs_dir: str | Path = "runs",
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> int:
    """Auto-register independent detector versions, recognizer versions, and E2E pairs."""
    rdir = Path(runs_dir)
    added = 0
    existing_reg = _ensure_component_lists(load_registry(registry_path))

    def _norm_path(val: str | None) -> str:
        if not val:
            return ""
        try:
            return Path(val).resolve().as_posix()
        except OSError:
            return str(val)

    known_det_paths = {_norm_path(v.get("model_path")) for v in existing_reg["det_versions"] if v.get("model_path")}
    known_rec_dirs = {_norm_path(v.get("model_dir")) for v in existing_reg["rec_versions"] if v.get("model_dir")}
    known_e2e_pairs = {
        (_norm_path(v.get("yolo_model_path")), _norm_path(v.get("ppocr_rec_model_dir")))
        for v in existing_reg["versions"]
    }

    if rdir.exists():
        for pt in sorted(rdir.rglob("yolo_best.pt")):
            parts = pt.relative_to(rdir).parts
            vid = "-".join(parts[:-1]) if len(parts) > 1 else pt.stem
            round_num = None
            for p in parts:
                if p.startswith("round_") and p[6:].isdigit():
                    round_num = int(p[6:])
            pt_norm = _norm_path(pt.as_posix())
            det_match = next(
                (v["version_id"] for v in existing_reg["det_versions"] if _norm_path(v.get("model_path")) == pt_norm),
                None,
            )
            if det_match:
                det_id = det_match
            else:
                det_id = f"det-{vid}"
                register_det_version(
                    {
                        "version_id": det_id,
                        "display_name": f"YOLO-OBB ({vid})",
                        "family": "evolution",
                        "round": round_num,
                        "backend": "ultralytics_pt",
                        "model_path": pt.resolve().as_posix(),
                        "notes": "Auto-discovered YOLO-OBB checkpoint",
                    },
                    registry_path=registry_path,
                )
                known_det_paths.add(pt_norm)
            rec_dir = pt.parent / "ppocr_rec_infer"
            rec_id = ""
            rec_norm = ""
            if rec_dir.exists() and ((rec_dir / "inference.json").exists() or (rec_dir / "inference.pdmodel").exists()):
                rec_norm = _norm_path(rec_dir.as_posix())
                rec_match = next(
                    (v["version_id"] for v in existing_reg["rec_versions"] if _norm_path(v.get("model_dir")) == rec_norm),
                    None,
                )
                if rec_match:
                    rec_id = rec_match
                else:
                    rec_id = f"rec-{vid}"
                    register_rec_version(
                        {
                            "version_id": rec_id,
                            "display_name": f"PP-OCRv5_mobile_rec ({vid})",
                            "family": "evolution",
                            "round": round_num,
                            "backend": "paddle_infer",
                            "model_name": "PP-OCRv5_mobile_rec",
                            "model_dir": rec_dir.resolve().as_posix(),
                            "notes": "Auto-discovered fine-tuned PP-OCRv5_mobile_rec",
                        },
                        registry_path=registry_path,
                    )
                    known_rec_dirs.add(rec_norm)
            if (pt_norm, rec_norm) in known_e2e_pairs:
                continue
            metrics_file = pt.parent / "metrics.json"
            metrics: dict[str, Any] = {}
            eval_manifest = ""
            if metrics_file.exists():
                raw = json.loads(metrics_file.read_text(encoding="utf-8"))
                metrics = raw.get("overall", {})
                eval_manifest = str(raw.get("eval_manifest", ""))
            register_version(
                {
                    "version_id": vid,
                    "display_name": f"进化轮次 {vid}",
                    "family": "evolution",
                    "round": round_num,
                    "backend": "ultralytics_pt",
                    "det_version_id": det_id,
                    "rec_version_id": rec_id,
                    "yolo_model_path": pt.resolve().as_posix(),
                    "ppocr_rec_model_dir": rec_dir.resolve().as_posix() if rec_id else "",
                    "metrics": metrics,
                    "eval_manifest": eval_manifest,
                    "notes": "Auto-discovered from runs/",
                },
                registry_path=registry_path,
            )
            known_e2e_pairs.add((pt_norm, rec_norm))
            added += 1

        # Standalone fine-tuned PP-OCR rec dirs without yolo_best.pt (skip already-registered paths)
        for inf_dir in sorted(rdir.rglob("ppocr_rec_infer")):
            if not inf_dir.is_dir():
                continue
            if not ((inf_dir / "inference.json").exists() or (inf_dir / "inference.pdmodel").exists()):
                continue
            rec_norm = _norm_path(inf_dir.as_posix())
            if rec_norm in known_rec_dirs:
                continue
            parts = inf_dir.relative_to(rdir).parts
            vid = "-".join(parts[:-1]) if len(parts) > 1 else inf_dir.parent.name
            register_rec_version(
                {
                    "version_id": f"rec-{vid}",
                    "display_name": f"PP-OCRv5_mobile_rec ({vid})",
                    "family": "evolution",
                    "backend": "paddle_infer",
                    "model_name": "PP-OCRv5_mobile_rec",
                    "model_dir": inf_dir.resolve().as_posix(),
                    "notes": "Auto-discovered fine-tuned PP-OCRv5_mobile_rec",
                },
                registry_path=registry_path,
            )
            known_rec_dirs.add(rec_norm)

        opt_dir = rdir / "optimized"
        if opt_dir.exists():
            for meta_file in sorted(opt_dir.rglob("variant_meta.json")):
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta.get("yolo_model_path"):
                    register_det_version(
                        {
                            "version_id": f"det-{meta['version_id']}",
                            "display_name": meta.get("display_name", meta["version_id"]),
                            "family": meta.get("family", "onnx"),
                            "round": meta.get("round"),
                            "backend": meta.get("backend", "onnxruntime"),
                            "model_path": meta["yolo_model_path"],
                            "size_mb": meta.get("size_mb"),
                            "sparsity_pct": meta.get("sparsity_pct", 0.0),
                            "notes": meta.get("notes", ""),
                        },
                        registry_path=registry_path,
                    )
                    meta.setdefault("det_version_id", f"det-{meta['version_id']}")
                register_version(meta, registry_path=registry_path)
                added += 1

    # Auto-register pre-cached host models as independent det/rec components + default E2E combos
    home = Path.home()
    cached_yolo11_obb = Path("yolo11n-obb.pt").resolve()
    cached_yolo = home / "weights" / "yolo26n.pt"
    paddlex_dir = home / ".paddlex" / "official_models"
    cached_rec_mobile = paddlex_dir / "PP-OCRv5_mobile_rec"
    cached_rec_server = paddlex_dir / "PP-OCRv5_server_rec"
    cached_det_v6 = paddlex_dir / "PP-OCRv6_medium_det"

    if cached_yolo11_obb.exists():
        register_det_version(
            {
                "version_id": "det-yolo11n-obb-pretrained",
                "display_name": "YOLO11n-OBB (预训练)",
                "family": "pretrained",
                "round": 0,
                "backend": "ultralytics_pt",
                "model_path": cached_yolo11_obb.as_posix(),
                "notes": "Downloaded Ultralytics OBB base checkpoint",
            },
            registry_path=registry_path,
        )
    if cached_yolo.exists():
        register_det_version(
            {
                "version_id": "det-yolo26n-cached",
                "display_name": "YOLO26n (本地缓存 HBB)",
                "family": "pretrained",
                "round": 0,
                "backend": "ultralytics_pt",
                "model_path": cached_yolo.as_posix(),
                "notes": "Host cache ~/weights/yolo26n.pt",
            },
            registry_path=registry_path,
        )
    if cached_det_v6.exists():
        register_det_version(
            {
                "version_id": "det-ppocrv6-medium-cached",
                "display_name": "PP-OCRv6_medium_det (本地缓存)",
                "family": "pretrained",
                "round": 0,
                "backend": "paddle_infer",
                "model_path": cached_det_v6.as_posix(),
                "notes": "Host cache ~/.paddlex/official_models/PP-OCRv6_medium_det",
            },
            registry_path=registry_path,
        )
    if cached_rec_mobile.exists():
        register_rec_version(
            {
                "version_id": "rec-ppocrv5-mobile-cached",
                "display_name": "PP-OCRv5_mobile_rec (本地缓存 17MB)",
                "family": "pretrained",
                "round": 0,
                "backend": "paddle_infer",
                "model_name": "PP-OCRv5_mobile_rec",
                "model_dir": cached_rec_mobile.as_posix(),
                "notes": "Host cache ~/.paddlex/official_models/PP-OCRv5_mobile_rec",
            },
            registry_path=registry_path,
        )
    if cached_rec_server.exists():
        register_rec_version(
            {
                "version_id": "rec-ppocrv5-server-cached",
                "display_name": "PP-OCRv5_server_rec (本地缓存 82MB)",
                "family": "pretrained",
                "round": 0,
                "backend": "paddle_infer",
                "model_name": "PP-OCRv5_server_rec",
                "model_dir": cached_rec_server.as_posix(),
                "notes": "Host cache ~/.paddlex/official_models/PP-OCRv5_server_rec",
            },
            registry_path=registry_path,
        )

    if cached_yolo.exists() and cached_rec_mobile.exists():
        existing = get_version("cached-yolo26n-v5mobile", registry_path)
        register_version(
            {
                **(existing or {}),
                "version_id": "cached-yolo26n-v5mobile",
                "display_name": "本地缓存 (yolo26n + PP-OCRv5_mobile_rec)",
                "family": "pretrained",
                "round": 0,
                "backend": "ultralytics_pt",
                "det_version_id": "det-yolo26n-cached",
                "rec_version_id": "rec-ppocrv5-mobile-cached",
                "yolo_model_path": cached_yolo.as_posix(),
                "ppocr_rec_model_name": "PP-OCRv5_mobile_rec",
                "ppocr_rec_model_dir": cached_rec_mobile.as_posix(),
                "notes": "Reused from host cache",
            },
            registry_path=registry_path,
        )
        added += 1
    if cached_yolo.exists() and cached_rec_server.exists():
        existing = get_version("cached-yolo26n-v5server", registry_path)
        register_version(
            {
                **(existing or {}),
                "version_id": "cached-yolo26n-v5server",
                "display_name": "本地缓存高精度 (yolo26n + PP-OCRv5_server_rec)",
                "family": "pretrained",
                "round": 0,
                "backend": "ultralytics_pt",
                "det_version_id": "det-yolo26n-cached",
                "rec_version_id": "rec-ppocrv5-server-cached",
                "yolo_model_path": cached_yolo.as_posix(),
                "ppocr_rec_model_name": "PP-OCRv5_server_rec",
                "ppocr_rec_model_dir": cached_rec_server.as_posix(),
                "notes": "Reused from host cache",
            },
            registry_path=registry_path,
        )
        added += 1
    if cached_det_v6.exists() and cached_rec_mobile.exists():
        existing = get_version("cached-ppocrv6det-v5mobile", registry_path)
        register_version(
            {
                **(existing or {}),
                "version_id": "cached-ppocrv6det-v5mobile",
                "display_name": "本地缓存纯PP-OCR (PP-OCRv6_medium_det + PP-OCRv5_mobile_rec)",
                "family": "pretrained",
                "round": 0,
                "backend": "paddle_infer",
                "det_version_id": "det-ppocrv6-medium-cached",
                "rec_version_id": "rec-ppocrv5-mobile-cached",
                "yolo_model_path": cached_det_v6.as_posix(),
                "ppocr_rec_model_name": "PP-OCRv5_mobile_rec",
                "ppocr_rec_model_dir": cached_rec_mobile.as_posix(),
                "notes": "Cached PaddleX det+rec models",
            },
            registry_path=registry_path,
        )
        added += 1
    return added


def get_version(version_id: str, registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any] | None:
    reg = load_registry(registry_path)
    for v in reg["versions"]:
        if v["version_id"] == version_id:
            return v
    return None


def evaluate_promotion_gate(
    candidate_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    same_testset: bool = True,
    max_map50_drop: float = 0.01,
    max_e2e_f1_drop: float = 0.01,
    max_latency_p50_ratio: float = 1.25,
) -> dict[str, Any]:
    """Admission gate checking candidate regression vs active baseline before deployment."""
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []

    if not candidate_metrics:
        return {"passed": False, "checks": [{"name": "candidate_evaluated", "ok": False, "detail": "missing metrics"}], "reasons": ["候选模型尚未在锁定测试集评测"]}
    if not baseline_metrics:
        return {"passed": True, "checks": [{"name": "baseline_present", "ok": True, "detail": "no baseline metrics"}], "reasons": []}

    checks.append({"name": "same_testset", "ok": bool(same_testset), "detail": f"same_testset={same_testset}"})
    if not same_testset:
        reasons.append("候选与基线非同一锁定测试集，无法可靠准入")

    cm, bm = candidate_metrics.get("det_map50"), baseline_metrics.get("det_map50")
    if isinstance(cm, (int, float)) and isinstance(bm, (int, float)):
        diff = round(float(cm) - float(bm), 4)
        ok = diff >= -max_map50_drop
        checks.append({"name": "det_map50_non_regression", "ok": ok, "detail": f"Δ={diff:+.4f} (thr>=-{max_map50_drop})"})
        if not ok:
            reasons.append(f"mAP@0.5 退化超限（Δ={diff:+.4f} < -{max_map50_drop}）")

    cf, bf = candidate_metrics.get("e2e_f1"), baseline_metrics.get("e2e_f1")
    if isinstance(cf, (int, float)) and isinstance(bf, (int, float)):
        diff = round(float(cf) - float(bf), 4)
        ok = diff >= -max_e2e_f1_drop
        checks.append({"name": "e2e_f1_non_regression", "ok": ok, "detail": f"Δ={diff:+.4f} (thr>=-{max_e2e_f1_drop})"})
        if not ok:
            reasons.append(f"E2E F1 退化超限（Δ={diff:+.4f} < -{max_e2e_f1_drop}）")

    cl, bl = candidate_metrics.get("latency_ms_p50"), baseline_metrics.get("latency_ms_p50")
    if isinstance(cl, (int, float)) and isinstance(bl, (int, float)) and bl > 0:
        ratio = round(float(cl) / float(bl), 3)
        ok = ratio <= max_latency_p50_ratio
        checks.append({"name": "latency_p50_budget", "ok": ok, "detail": f"ratio={ratio:.2f}x (thr<={max_latency_p50_ratio}x)"})
        if not ok:
            reasons.append(f"P50 时延超预算（{ratio:.2f}x > {max_latency_p50_ratio}x）")

    return {"passed": all(c["ok"] for c in checks), "checks": checks, "reasons": reasons}


def _write_active_meta(version: dict[str, Any], active_meta_path: str | Path) -> None:
    save_json(
        {
            "model_version": version["version_id"],
            "family": version.get("family", "evolution"),
            "backend": version.get("backend", "ultralytics_pt"),
            "yolo_model_path": version["yolo_model_path"],
            "ppocr_rec_model_name": version.get("ppocr_rec_model_name", "PP-OCRv5_mobile_rec"),
            "ppocr_rec_model_dir": version.get("ppocr_rec_model_dir", ""),
            "dataset_version": version.get("dataset_version", ""),
            "code_version": version.get("code_version", ""),
            "switched_at": _utc_now(),
        },
        active_meta_path,
    )


def switch_active_version(
    version_id: str,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    active_meta_path: str | Path = DEFAULT_ACTIVE_META_PATH,
    record_history: bool = True,
    enforce_gate: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    reg = load_registry(registry_path)
    target = next((v for v in reg["versions"] if v["version_id"] == version_id), None)
    if target is None:
        raise KeyError(f"Model version not found in registry: {version_id}")

    prev = reg.get("active_version_id")
    if enforce_gate and not force and prev and prev != version_id:
        base = next((v for v in reg["versions"] if v["version_id"] == prev), {})
        t_em = str(target.get("eval_manifest", ""))
        b_em = str(base.get("eval_manifest", ""))
        same = bool(
            (t_em and b_em and t_em == b_em)
            or (
                target.get("metrics", {}).get("images")
                and target.get("metrics", {}).get("images") == base.get("metrics", {}).get("images")
            )
        )
        gate = evaluate_promotion_gate(target.get("metrics", {}) or {}, base.get("metrics", {}) or {}, same_testset=same)
        if not gate["passed"]:
            raise RuntimeError("指标准入校验未通过：" + "；".join(gate["reasons"]))

    if record_history and prev and prev != version_id:
        stack = list(reg.get("previous_version_stack", []))
        stack.append(prev)
        reg["previous_version_stack"] = stack[-20:]  # keep bounded rollback stack

    reg["active_version_id"] = version_id
    save_registry(reg, registry_path)
    _write_active_meta(target, active_meta_path)
    return target


def rollback_version(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    active_meta_path: str | Path = DEFAULT_ACTIVE_META_PATH,
) -> dict[str, Any]:
    reg = load_registry(registry_path)
    stack = list(reg.get("previous_version_stack", []))
    if not stack:
        raise RuntimeError("No previous model version in rollback stack.")
    target_id = stack.pop()
    reg["previous_version_stack"] = stack
    target = next((v for v in reg["versions"] if v["version_id"] == target_id), None)
    if target is None:
        raise KeyError(f"Rollback target missing from registry: {target_id}")
    reg["active_version_id"] = target_id
    save_registry(reg, registry_path)
    _write_active_meta(target, active_meta_path)
    return target


def list_registry_rows(registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> list[list[Any]]:
    reg = _ensure_component_lists(load_registry(registry_path))
    active_id = reg.get("active_version_id")
    rows: list[list[Any]] = []
    for v in reg["versions"]:
        m = v.get("metrics", {}) or {}
        path_str = v.get("yolo_model_path", "")
        local_exists = Path(path_str).exists() if path_str else False
        status = "ACTIVE" if v["version_id"] == active_id else ("READY" if local_exists or v["family"] == "pretrained" else "WEIGHT_MISSING")
        rows.append(
            [
                v["version_id"],
                v.get("det_version_id") or "-",
                v.get("rec_version_id") or "-",
                v.get("family", ""),
                m.get("total_size_mb", v.get("size_mb") if v.get("size_mb") is not None else "-"),
                f"{v.get('sparsity_pct', 0.0):.1f}%",
                m.get("det_map50", "-"),
                m.get("det_hmean", "-"),
                m.get("rec_gt_exact_acc", m.get("rec_exact_acc", "-")),
                m.get("e2e_f1", "-"),
                m.get("latency_ms_p50", m.get("latency_ms", "-")),
                status,
            ]
        )
    return rows
