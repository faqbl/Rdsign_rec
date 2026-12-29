"""Final Experiment E2: Line-level (CTW1500/reflow) 3x Oversampling for YOLO-OBB on v3."""

from __future__ import annotations

import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path("/home/r/Projects/labelstudio")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import ImageRecord, assert_no_leakage, load_yaml, read_jsonl, save_json, sha256_file
from src.eval.evaluator import run_evaluation
from src.exporters.export_datasets import export_yolo_obb
from src.train.train_yolo_obb import train_yolo_obb

OUT_DIR = REPO_ROOT / "reports" / "final_experiments" / "exp_e2_oversample"
EVAL_VIEW = REPO_ROOT / "reports" / "final_experiments" / "test_v3_eval_view.jsonl"
V3_TRAIN = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "train.jsonl"
V3_VAL = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "val.jsonl"
V3_TEST = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "test.jsonl"
V3_REC = str(REPO_ROOT / "runs" / "jobs" / "v3-joint-20261228_052807" / "ppocr_rec_infer")
V3_BASE_EVAL = REPO_ROOT / "reports" / "final_experiments" / "eval_runs" / "v3-joint-20261228_052807.json"

OVERSAMPLE_FACTOR = 3


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(REPO_ROOT / "configs/project.yaml")
    v3_train = read_jsonl(V3_TRAIN)
    v3_val = read_jsonl(V3_VAL)
    v3_test = read_jsonl(V3_TEST)
    assert_no_leakage(v3_train, v3_test, context="e2_train_vs_test")
    assert_no_leakage(v3_val, v3_test, context="e2_val_vs_test")

    # Duplicate CTW1500/user_feedback line-level images 3x with unique image_id symlinks
    train_os: list[ImageRecord] = []
    for rec in v3_train:
        train_os.append(rec)
        if rec.domain in ("ctw1500", "user_feedback"):
            for k in range(1, OVERSAMPLE_FACTOR):
                dup = copy.deepcopy(rec)
                dup.image_id = f"{rec.image_id}__os{k}"
                train_os.append(dup)

    dom_before = dict(Counter(r.domain for r in v3_train))
    dom_after = dict(Counter(r.domain for r in train_os))
    print(f"E2 oversample train: {len(v3_train)} {dom_before} -> {len(train_os)} {dom_after}", flush=True)

    ds_dir = OUT_DIR / "yolo_ds"
    export_yolo_obb(train_os, REPO_ROOT, ds_dir, split_name="train", single_class=True, class_names=["text"])
    export_yolo_obb(v3_val, REPO_ROOT, ds_dir, split_name="val", single_class=True, class_names=["text"])
    ds_yaml = ds_dir / "dataset.yaml"
    ds_yaml.write_text(
        f"path: {ds_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: text\n",
        encoding="utf-8",
    )

    ycfg = cfg["models"]["yolo"]
    t0 = time.perf_counter()
    best_pt = train_yolo_obb(
        dataset_yaml=ds_yaml,
        run_dir=OUT_DIR,
        base_weights=str(REPO_ROOT / "yolo11n-obb.pt"),
        imgsz=int(ycfg["imgsz"]),
        epochs=40,  # match v3 Admin Console joint training epoch cap (early stop patience=10)
        batch=int(ycfg["batch"]),
        lr0=float(ycfg["lr0"]),
        workers=int(ycfg["workers"]),
        device="0",
        patience=int(ycfg["patience"]),
        amp=bool(ycfg.get("amp", True)),
        seed=int(cfg["project"]["seed"]),
    )
    train_s = round(time.perf_counter() - t0, 1)

    metrics = run_evaluation(
        eval_manifest=EVAL_VIEW,
        repo_root=REPO_ROOT,
        cfg=cfg,
        yolo_weights=str(best_pt),
        rec_model_name="PP-OCRv5_mobile_rec",
        rec_model_dir=V3_REC,
        device="cuda:0",
        out_path=OUT_DIR / "metrics_v3_test.json",
        latency_warmup=3,
        latency_iters=20,
        run_decoupled_rec=False,
    )
    base_v3 = json.loads(V3_BASE_EVAL.read_text(encoding="utf-8")) if V3_BASE_EVAL.exists() else {}

    def _pred_to_gt(by_dom: dict) -> dict[str, float]:
        return {
            d: round(m["pred_boxes"] / max(m["gt_boxes"], 1), 3)
            for d, m in by_dom.items()
        }

    summary = {
        "source_eval_manifest": V3_TEST.as_posix(),
        "source_eval_sha256": sha256_file(V3_TEST),
        "oversample_factor": OVERSAMPLE_FACTOR,
        "train_domain_before": dom_before,
        "train_domain_after": dom_after,
        "train_images_before": len(v3_train),
        "train_images_after": len(train_os),
        "train_seconds": train_s,
        "baseline_v3": {
            "overall": base_v3.get("overall", {}),
            "by_domain": base_v3.get("by_domain", {}),
            "pred_to_gt": _pred_to_gt(base_v3.get("by_domain", {})),
        },
        "oversampled_3x": {
            "overall": metrics["overall"],
            "by_domain": metrics["by_domain"],
            "pred_to_gt": _pred_to_gt(metrics["by_domain"]),
        },
    }
    save_json(summary, OUT_DIR / "exp_e2_summary.json")
    print("ALL DONE: Exp E2 Oversample:", metrics["overall"], summary["oversampled_3x"]["pred_to_gt"])


if __name__ == "__main__":
    main()
