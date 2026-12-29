"""Final Experiment C: Lightweighting & Deployment Tradeoff Benchmark on v3-joint-20261228_052807."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/r/Projects/labelstudio")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import load_yaml, save_json, sha256_file
from src.eval.evaluator import run_evaluation
from src.optimize.export_variants import (
    export_yolo_onnx,
    prune_yolo_l1_unstructured,
    quantize_onnx_dynamic_int8,
)
from src.registry.model_registry import register_det_version, register_version

OUT_DIR = REPO_ROOT / "reports" / "final_experiments"
OPT_ROOT = REPO_ROOT / "runs" / "optimized"
EVAL_VIEW = OUT_DIR / "test_v3_eval_view.jsonl"
V3_TEST = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "test.jsonl"

SRC_PT = REPO_ROOT / "runs" / "jobs" / "v3-joint-20261228_052807" / "yolo_best.pt"
REC_DIR = str(REPO_ROOT / "runs" / "jobs" / "v3-joint-20261228_052807" / "ppocr_rec_infer")
REC_NAME = "PP-OCRv5_mobile_rec"
REC_VER_ID = "rec-v3-joint-20261228_052807"


def _export_fp16_safe(pt_path: Path, out_dir: Path, version_id: str, imgsz: int = 640) -> dict[str, Any]:
    """Export FP16 ONNX using Ultralytics; fall back to onnxconverter_common if needed."""
    try:
        return export_yolo_onnx(pt_path, out_dir, version_id, imgsz=imgsz, half=True)
    except Exception as exc:
        print(f"[WARN] Ultralytics half=True export failed ({exc}); trying onnx FP32->FP16 conversion", flush=True)
        import onnx
        from onnxconverter_common import float16

        fp32_onnx = OPT_ROOT / "v3-yolo-onnx-fp32" / "v3-yolo-onnx-fp32.onnx"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{version_id}.onnx"
        model = onnx.load(str(fp32_onnx))
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, str(dst))
        meta = {
            "version_id": version_id,
            "display_name": f"FP16 ONNX ({pt_path.stem})",
            "family": "quantized_fp16",
            "backend": "onnxruntime",
            "yolo_model_path": dst.as_posix(),
            "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
            "sparsity_pct": 0.0,
            "notes": f"Converted from FP32 ONNX via onnxconverter_common keep_io_types=True (fallback: {exc})",
        }
        save_json(meta, out_dir / "variant_meta.json")
        register_version(meta)
        return meta


def _sync_registry_e2e(meta: dict[str, Any], gpu_metrics: dict[str, Any] | None, cpu_metrics: dict[str, Any] | None) -> None:
    vid = meta["version_id"]
    det_id = f"det-{vid}"
    register_det_version(
        {
            "version_id": det_id,
            "display_name": meta.get("display_name", vid),
            "family": meta.get("family", "onnx"),
            "round": 3,
            "backend": meta.get("backend", "onnxruntime"),
            "model_path": meta["yolo_model_path"],
            "size_mb": meta.get("size_mb"),
            "sparsity_pct": meta.get("sparsity_pct", 0.0),
            "notes": meta.get("notes", ""),
        }
    )
    ov_gpu = (gpu_metrics or {}).get("overall", {})
    ov_cpu = (cpu_metrics or {}).get("overall", {})
    cpu_note = f" | CPU p50={ov_cpu.get('latency_ms_p50')}ms" if ov_cpu else ""
    det_mb = float(meta.get("size_mb") or 0.0)
    rec_mb = 16.04
    register_version(
        {
            "version_id": vid,
            "display_name": f"{meta.get('display_name', vid)} + rec-v3",
            "family": meta.get("family", "onnx"),
            "round": 3,
            "backend": f"{meta.get('backend', 'onnxruntime')}+paddle_infer",
            "det_version_id": det_id,
            "rec_version_id": REC_VER_ID,
            "yolo_model_path": meta["yolo_model_path"],
            "ppocr_rec_model_name": REC_NAME,
            "ppocr_rec_model_dir": REC_DIR,
            "size_mb": round(det_mb + rec_mb, 2),
            "sparsity_pct": meta.get("sparsity_pct", 0.0),
            "metrics": ov_gpu or ov_cpu,
            "eval_manifest": V3_TEST.as_posix(),
            "notes": f"{meta.get('notes', '')}{cpu_note}",
        }
    )


def _eval_det_only_latency(weights_path: str, device: str, sample_paths: list[Path], imgsz: int = 640, warmup: int = 5) -> dict[str, Any]:
    """Measure pure detector inference latency (without PP-OCR rec) to isolate compression speedup."""
    import cv2
    import math
    from ultralytics import YOLO

    is_onnx = weights_path.lower().endswith(".onnx")
    model = YOLO(weights_path, task="obb") if is_onnx else YOLO(weights_path)
    imgs = [cv2.imread(str(p)) for p in sample_paths[:40]]
    imgs = [im for im in imgs if im is not None]
    for im in imgs[:warmup]:
        model.predict(source=im, conf=0.25, iou=0.45, imgsz=imgsz, device=device, verbose=False)
    times: list[float] = []
    for im in imgs:
        t0 = time.perf_counter()
        model.predict(source=im, conf=0.25, iou=0.45, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    s = sorted(times)

    def pct(q: float) -> float:
        idx = (len(s) - 1) * q
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return round(float(s[lo] + (s[hi] - s[lo]) * (idx - lo)), 2)

    return {
        "n_images": len(s),
        "det_latency_ms_mean": round(sum(s) / max(len(s), 1), 2),
        "det_latency_ms_p50": pct(0.50),
        "det_latency_ms_p95": pct(0.95),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OPT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(REPO_ROOT / "configs/project.yaml")

    try:
        import onnxruntime as ort

        ort_providers = ort.get_available_providers()
        ort_version = ort.__version__
    except Exception as exc:
        ort_providers = [f"error:{exc}"]
        ort_version = "unknown"
    print(f"ONNXRuntime version={ort_version}, providers={ort_providers}", flush=True)

    # 1. Export all variants
    variants: list[dict[str, Any]] = [
        {
            "version_id": "v3-joint-20261228_052807",
            "display_name": "PT FP32 (v3 baseline)",
            "family": "evolution",
            "backend": "ultralytics_pt",
            "yolo_model_path": SRC_PT.as_posix(),
            "size_mb": round(SRC_PT.stat().st_size / (1024 * 1024), 2),
            "sparsity_pct": 0.0,
            "notes": "Original trained YOLO11n-OBB FP32 checkpoint",
        }
    ]

    print("Exporting ONNX FP32 ...", flush=True)
    m_fp32 = export_yolo_onnx(SRC_PT, OPT_ROOT / "v3-yolo-onnx-fp32", "v3-yolo-onnx-fp32", imgsz=640, half=False)
    variants.append(m_fp32)

    print("Exporting ONNX FP16 ...", flush=True)
    m_fp16 = _export_fp16_safe(SRC_PT, OPT_ROOT / "v3-yolo-onnx-fp16", "v3-yolo-onnx-fp16", imgsz=640)
    variants.append(m_fp16)

    print("Exporting ONNX INT8 dynamic quant ...", flush=True)
    m_int8 = quantize_onnx_dynamic_int8(Path(m_fp32["yolo_model_path"]), OPT_ROOT / "v3-yolo-onnx-int8", "v3-yolo-onnx-int8")
    variants.append(m_int8)

    for amt, vid in [(0.2, "v3-yolo-prune20"), (0.4, "v3-yolo-prune40")]:
        print(f"Applying L1 unstructured pruning {int(amt*100)}% ({vid}) ...", flush=True)
        m_p = prune_yolo_l1_unstructured(SRC_PT, OPT_ROOT / vid, vid, amount=amt)
        variants.append(m_p)

    # 2. Evaluate each variant on GPU and CPU (same 156-img v3 test view)
    from src.common import read_jsonl

    sample_paths = [REPO_ROOT / r.image_path for r in read_jsonl(EVAL_VIEW)]
    results: list[dict[str, Any]] = []
    for v in variants:
        vid = v["version_id"]
        print(f"\n=== Benchmarking {vid} ({v['display_name']}, det_size={v['size_mb']}MB, sparsity={v.get('sparsity_pct', 0)}%) ===", flush=True)
        entry: dict[str, Any] = {"variant": v, "gpu": None, "cpu": None, "det_only_gpu": None, "det_only_cpu": None, "errors": {}}

        for dev in ("cuda:0", "cpu"):
            out_file = OUT_DIR / "eval_lightweight" / f"{vid}__{dev.replace(':', '_')}.json"
            try:
                res = run_evaluation(
                    eval_manifest=EVAL_VIEW,
                    repo_root=REPO_ROOT,
                    cfg=cfg,
                    yolo_weights=v["yolo_model_path"],
                    rec_model_name=REC_NAME,
                    rec_model_dir=REC_DIR,
                    device=dev,
                    out_path=out_file,
                    latency_warmup=3,
                    latency_iters=20,
                    run_decoupled_rec=False,  # recognizer identical across all variants
                )
                key = "gpu" if dev == "cuda:0" else "cpu"
                entry[key] = {
                    "overall": res["overall"],
                    "by_domain": res["by_domain"],
                }
                ov = res["overall"]
                print(
                    f"  [{dev}] mAP50={ov['det_map50']:.4f} detH={ov['det_hmean']:.4f} "
                    f"e2eF1={ov['e2e_f1']:.4f} p50={ov['latency_ms_p50']:.2f}ms p95={ov['latency_ms_p95']:.2f}ms",
                    flush=True,
                )
            except Exception as exc:
                key = "gpu" if dev == "cuda:0" else "cpu"
                entry["errors"][key] = f"{type(exc).__name__}: {exc}"
                print(f"  [{dev}] FAILED: {exc}", flush=True)

            try:
                det_lat = _eval_det_only_latency(v["yolo_model_path"], dev, sample_paths, imgsz=640, warmup=5)
                entry["det_only_gpu" if dev == "cuda:0" else "det_only_cpu"] = det_lat
                print(f"  [{dev} det-only] p50={det_lat['det_latency_ms_p50']:.2f}ms p95={det_lat['det_latency_ms_p95']:.2f}ms", flush=True)
            except Exception as exc:
                entry["errors"][f"det_only_{dev}"] = f"{type(exc).__name__}: {exc}"

        if vid != "v3-joint-20261228_052807":
            _sync_registry_e2e(v, entry["gpu"], entry["cpu"])
        results.append(entry)

    # Save structured summary
    summary = {
        "source_eval_manifest": V3_TEST.as_posix(),
        "source_eval_sha256": sha256_file(V3_TEST),
        "baseline_version": "v3-joint-20261228_052807",
        "rec_fixed": REC_VER_ID,
        "ort_version": ort_version,
        "ort_providers": ort_providers,
        "results": results,
    }
    save_json(summary, OUT_DIR / "exp_c_lightweight.json")
    print("ALL DONE: Exp C Lightweight")


if __name__ == "__main__":
    main()
