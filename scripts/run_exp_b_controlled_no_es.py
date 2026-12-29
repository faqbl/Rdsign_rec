"""Follow-up Experiment B2: Controlled fixed-epoch (epochs=35, no early-stopping) + det-only active vs random."""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/r/Projects/labelstudio")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import ImageRecord, load_yaml, read_jsonl, save_json
from src.eval.evaluator import run_evaluation
from src.exporters.export_datasets import export_yolo_obb
from src.sampler.active_learning import compute_average_hash, hamming_distance
from src.train.train_yolo_obb import train_yolo_obb

B_DIR = REPO_ROOT / "reports" / "final_experiments" / "exp_b_active_vs_random"
OUT_DIR = B_DIR / "controlled_no_es"
EVAL_VIEW = REPO_ROOT / "reports" / "final_experiments" / "test_v3_eval_view.jsonl"
V0_TRAIN = REPO_ROOT / "data" / "versions" / "v0" / "manifests" / "train.jsonl"
V0_VAL = REPO_ROOT / "data" / "versions" / "v0" / "manifests" / "val.jsonl"
V0_TEST = REPO_ROOT / "data" / "versions" / "v0" / "manifests" / "test.jsonl"
V3_TRAIN = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "train.jsonl"
V3_VAL = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "val.jsonl"
V0_REC = str(REPO_ROOT / "runs" / "jobs" / "v0-joint-20261227_140828" / "ppocr_rec_infer")

BUDGET = 50
EPOCHS = 35
RANDOM_SEEDS = [42, 1024, 2025]


def _ctw36(metrics: dict[str, Any]) -> dict[str, Any]:
    bd = metrics["by_domain"]
    c6, uf = bd["ctw1500"], bd["user_feedback"]
    c_gt = c6["gt_boxes"] + uf["gt_boxes"]
    c_pr = c6["pred_boxes"] + uf["pred_boxes"]
    det_tp = round(c6["det_recall"] * c6["gt_boxes"]) + round(uf["det_recall"] * uf["gt_boxes"])
    e2e_tp = round(c6["e2e_recall"] * c6["gt_boxes"]) + round(uf["e2e_recall"] * uf["gt_boxes"])
    cp, cr = det_tp / max(c_pr, 1), det_tp / max(c_gt, 1)
    ep, er = e2e_tp / max(c_pr, 1), e2e_tp / max(c_gt, 1)
    return {
        "images": c6["images"] + uf["images"],
        "gt_boxes": c_gt,
        "pred_boxes": c_pr,
        "pred_to_gt": round(c_pr / max(c_gt, 1), 3),
        "det_hmean": round(2 * cp * cr / max(cp + cr, 1e-9), 4),
        "e2e_f1": round(2 * ep * er / max(ep + er, 1e-9), 4),
    }


def _train_last_and_eval(tag: str, train_recs: list[ImageRecord], val_recs: list[ImageRecord], cfg: dict[str, Any]) -> dict[str, Any]:
    run_dir = OUT_DIR / tag
    eval_file = run_dir / "metrics_last_v3_test.json"
    if eval_file.exists():
        return json.loads(eval_file.read_text(encoding="utf-8"))

    ds_dir = run_dir / "yolo_ds"
    export_yolo_obb(train_recs, REPO_ROOT, ds_dir, split_name="train", single_class=True, class_names=["text"])
    export_yolo_obb(val_recs, REPO_ROOT, ds_dir, split_name="val", single_class=True, class_names=["text"])
    ds_yaml = ds_dir / "dataset.yaml"
    ds_yaml.write_text(
        f"path: {ds_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: text\n",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    print(f"\n=== [No-ES ep={EPOCHS}] Training {tag} (train={len(train_recs)}) ===", flush=True)
    train_yolo_obb(
        dataset_yaml=ds_yaml,
        run_dir=run_dir,
        base_weights=str(REPO_ROOT / "yolo11n-obb.pt"),
        imgsz=640,
        epochs=EPOCHS,
        batch=8,
        lr0=0.002,
        workers=2,
        device="0",
        patience=0,  # disable early stopping -> fixed schedule, evaluate last.pt
        amp=True,
        seed=42,
    )
    train_s = round(time.perf_counter() - t0, 1)
    last_pt = run_dir / "yolo_obb" / "weights" / "last.pt"
    metrics = run_evaluation(
        eval_manifest=EVAL_VIEW,
        repo_root=REPO_ROOT,
        cfg=cfg,
        yolo_weights=str(last_pt),
        rec_model_name="PP-OCRv5_mobile_rec",
        rec_model_dir=V0_REC,
        device="cuda:0",
        out_path=eval_file,
        latency_warmup=3,
        latency_iters=20,
        run_decoupled_rec=False,
    )
    metrics["tag"] = tag
    metrics["train_seconds"] = train_s
    metrics["ctw_merged_36"] = _ctw36(metrics)
    save_json(metrics, eval_file)
    ov = metrics["overall"]
    print(
        f"  [{tag} last.pt] mAP50={ov['det_map50']:.4f} detH={ov['det_hmean']:.4f} e2eF1={ov['e2e_f1']:.4f} "
        f"| ctw36 detH={metrics['ctw_merged_36']['det_hmean']:.4f} | total_text detH={metrics['by_domain']['total_text']['det_hmean']:.4f} ({train_s}s)",
        flush=True,
    )
    return metrics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(REPO_ROOT / "configs/project.yaml")

    v0_train = read_jsonl(V0_TRAIN)
    v0_val = read_jsonl(V0_VAL)
    v0_test = read_jsonl(V0_TEST)
    v3_train = read_jsonl(V3_TRAIN)
    v3_val = read_jsonl(V3_VAL)

    v0_ids = {r.image_id for r in (v0_train + v0_val + v0_test)}
    pool_map = {r.image_id: r for r in (v3_train + v3_val) if r.image_id not in v0_ids and r.domain != "total_text"}

    sel_prev = json.loads((B_DIR / "selection_stats.json").read_text(encoding="utf-8"))
    scores = json.loads((B_DIR / "candidate_scores_v0.json").read_text(encoding="utf-8"))["scores"]

    # Active E2E (reuse exact IDs from Exp B)
    active_e2e_ids = sel_prev["active_stats"]["image_ids"]
    active_e2e_recs = [pool_map[i] for i in active_e2e_ids]

    # Active Det-Only (det_uncertainty + pHash diversity, matching yolo_only objective!)
    ranked_det = sorted(scores, key=lambda x: (x["det_uncertainty"], x["geometry_difficulty"]), reverse=True)
    det_sel_ids: list[str] = []
    deferred: list[str] = []
    seen_h: list[int] = []
    for row in ranked_det:
        if len(det_sel_ids) >= BUDGET:
            break
        iid = row["image_id"]
        ph = compute_average_hash(REPO_ROOT / pool_map[iid].image_path)
        if ph is not None and any(hamming_distance(ph, h) <= 6 for h in seen_h):
            deferred.append(iid)
            continue
        if ph is not None:
            seen_h.append(ph)
        det_sel_ids.append(iid)
    for iid in deferred:
        if len(det_sel_ids) >= BUDGET:
            break
        det_sel_ids.append(iid)
    active_det_recs = [pool_map[i] for i in det_sel_ids]

    # Random seeds (reuse exact IDs from Exp B)
    rand_map = {sd: [pool_map[i] for i in sel_prev["random_stats"][str(sd)]["image_ids"]] for sd in RANDOM_SEEDS}

    # Check active_e2e ep23 last.pt first (zero training cost)
    prev_last = B_DIR / "runs" / "active_e2e_b50" / "yolo_obb" / "weights" / "last.pt"
    prev_last_m = run_evaluation(
        eval_manifest=EVAL_VIEW,
        repo_root=REPO_ROOT,
        cfg=cfg,
        yolo_weights=str(prev_last),
        rec_model_name="PP-OCRv5_mobile_rec",
        rec_model_dir=V0_REC,
        device="cuda:0",
        out_path=OUT_DIR / "active_e2e_prev_ep23_last.json",
        latency_warmup=3,
        latency_iters=20,
        run_decoupled_rec=False,
    )
    prev_last_m["ctw_merged_36"] = _ctw36(prev_last_m)

    res_act_e2e = _train_last_and_eval("active_e2e_ep35", v0_train + active_e2e_recs, v0_val, cfg)
    res_act_det = _train_last_and_eval("active_detonly_ep35", v0_train + active_det_recs, v0_val, cfg)
    res_rands = [_train_last_and_eval(f"random_seed{sd}_ep35", v0_train + rand_map[sd], v0_val, cfg) for sd in RANDOM_SEEDS]

    def _agg(getter) -> dict[str, Any]:
        vals = [float(getter(r)) for r in res_rands]
        return {"mean": round(statistics.mean(vals), 4), "std": round(statistics.stdev(vals), 4), "values": vals}

    summary = {
        "epochs_fixed": EPOCHS,
        "patience": 0,
        "active_detonly_ids": det_sel_ids,
        "active_detonly_mean_u_det": round(
            sum(r["det_uncertainty"] for r in scores if r["image_id"] in set(det_sel_ids)) / len(det_sel_ids), 4
        ),
        "active_e2e_prev_ep23_last": {
            "overall": prev_last_m["overall"],
            "by_domain": prev_last_m["by_domain"],
            "ctw_merged_36": prev_last_m["ctw_merged_36"],
        },
        "active_e2e_ep35": {"overall": res_act_e2e["overall"], "by_domain": res_act_e2e["by_domain"], "ctw_merged_36": res_act_e2e["ctw_merged_36"]},
        "active_detonly_ep35": {"overall": res_act_det["overall"], "by_domain": res_act_det["by_domain"], "ctw_merged_36": res_act_det["ctw_merged_36"]},
        "random_runs": [{"seed": sd, "overall": r["overall"], "by_domain": r["by_domain"], "ctw_merged_36": r["ctw_merged_36"]} for sd, r in zip(RANDOM_SEEDS, res_rands)],
        "random_agg": {
            "det_map50": _agg(lambda r: r["overall"]["det_map50"]),
            "det_hmean": _agg(lambda r: r["overall"]["det_hmean"]),
            "e2e_f1": _agg(lambda r: r["overall"]["e2e_f1"]),
            "total_text_det_hmean": _agg(lambda r: r["by_domain"]["total_text"]["det_hmean"]),
            "user_feedback_det_hmean": _agg(lambda r: r["by_domain"]["user_feedback"]["det_hmean"]),
            "ctw_merged_36_det_hmean": _agg(lambda r: r["ctw_merged_36"]["det_hmean"]),
            "ctw_merged_36_e2e_f1": _agg(lambda r: r["ctw_merged_36"]["e2e_f1"]),
        },
    }
    save_json(summary, OUT_DIR / "exp_b2_no_es_summary.json")
    print("ALL DONE: Exp B2 Controlled No-ES")


if __name__ == "__main__":
    main()
