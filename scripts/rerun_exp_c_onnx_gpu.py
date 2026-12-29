"""Re-benchmark exported ONNX variants in a fresh process with onnxruntime-gpu (CUDAExecutionProvider)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/r/Projects/labelstudio")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import load_yaml, read_jsonl, save_json
from src.eval.evaluator import run_evaluation

OUT_DIR = REPO_ROOT / "reports" / "final_experiments"
EVAL_VIEW = OUT_DIR / "test_v3_eval_view.jsonl"
REC_DIR = str(REPO_ROOT / "runs" / "jobs" / "v3-joint-20261228_052807" / "ppocr_rec_infer")
REC_NAME = "PP-OCRv5_mobile_rec"


def _eval_det_only_gpu(weights_path: str, sample_paths: list[Path], imgsz: int = 640, warmup: int = 5) -> dict[str, Any]:
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights_path, task="obb")
    imgs = [cv2.imread(str(p)) for p in sample_paths[:40]]
    imgs = [im for im in imgs if im is not None]
    for im in imgs[:warmup]:
        model.predict(source=im, conf=0.25, iou=0.45, imgsz=imgsz, device="cuda:0", verbose=False)
    times: list[float] = []
    for im in imgs:
        t0 = time.perf_counter()
        model.predict(source=im, conf=0.25, iou=0.45, imgsz=imgsz, device="cuda:0", verbose=False)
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
    import onnxruntime as ort

    providers = ort.get_available_providers()
    print(f"Fresh process ORT {ort.__version__}, providers={providers}", flush=True)

    cfg = load_yaml(REPO_ROOT / "configs/project.yaml")
    summary_path = OUT_DIR / "exp_c_lightweight.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["ort_providers_fresh_gpu"] = providers

    sample_paths = [REPO_ROOT / r.image_path for r in read_jsonl(EVAL_VIEW)]
    target_ids = {"v3-yolo-onnx-fp32", "v3-yolo-onnx-fp16", "v3-yolo-onnx-int8"}

    for item in summary["results"]:
        v = item["variant"]
        vid = v["version_id"]
        if vid not in target_ids:
            continue
        print(f"\n=== Fresh GPU re-bench: {vid} ===", flush=True)
        try:
            out_file = OUT_DIR / "eval_lightweight" / f"{vid}__cuda_0_ortgpu.json"
            res = run_evaluation(
                eval_manifest=EVAL_VIEW,
                repo_root=REPO_ROOT,
                cfg=cfg,
                yolo_weights=v["yolo_model_path"],
                rec_model_name=REC_NAME,
                rec_model_dir=REC_DIR,
                device="cuda:0",
                out_path=out_file,
                latency_warmup=3,
                latency_iters=20,
                run_decoupled_rec=False,
            )
            det_lat = _eval_det_only_gpu(v["yolo_model_path"], sample_paths)
            item["gpu_ort_cuda"] = {"overall": res["overall"], "by_domain": res["by_domain"]}
            item["det_only_gpu_ort_cuda"] = det_lat
            ov = res["overall"]
            print(
                f"  [ORT-GPU] mAP50={ov['det_map50']:.4f} e2eF1={ov['e2e_f1']:.4f} "
                f"e2e_p50={ov['latency_ms_p50']:.2f}ms | det_only_p50={det_lat['det_latency_ms_p50']:.2f}ms",
                flush=True,
            )
        except Exception as exc:
            item["errors"]["gpu_ort_cuda"] = f"{type(exc).__name__}: {exc}"
            print(f"  [ORT-GPU] FAILED: {exc}", flush=True)

    save_json(summary, summary_path)
    print("DONE: Fresh ORT GPU re-benchmark")


if __name__ == "__main__":
    main()
