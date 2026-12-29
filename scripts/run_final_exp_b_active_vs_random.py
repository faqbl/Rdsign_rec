"""Final Experiment B: Active/Feedback-Guided vs Random Sampling (YOLO-OBB only, fixed budget B=50)."""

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

from src.common import ImageRecord, assert_no_leakage, load_yaml, read_jsonl, save_json, sha256_file
from src.eval.evaluator import run_evaluation
from src.exporters.export_datasets import export_yolo_obb
from src.pipeline.e2e import SceneTextE2EPipeline
from src.sampler.active_learning import score_prediction, select_batch
from src.train.train_yolo_obb import train_yolo_obb

OUT_DIR = REPO_ROOT / "reports" / "final_experiments" / "exp_b_active_vs_random"
EVAL_VIEW = REPO_ROOT / "reports" / "final_experiments" / "test_v3_eval_view.jsonl"
V0_TRAIN = REPO_ROOT / "data" / "versions" / "v0" / "manifests" / "train.jsonl"
V0_VAL = REPO_ROOT / "data" / "versions" / "v0" / "manifests" / "val.jsonl"
V0_TEST = REPO_ROOT / "data" / "versions" / "v0" / "manifests" / "test.jsonl"
V3_TRAIN = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "train.jsonl"
V3_VAL = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "val.jsonl"
V3_TEST = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "test.jsonl"

V0_DET = str(REPO_ROOT / "runs" / "jobs" / "v0-joint-20261227_140828" / "yolo_best.pt")
V0_REC = str(REPO_ROOT / "runs" / "jobs" / "v0-joint-20261227_140828" / "ppocr_rec_infer")
REC_NAME = "PP-OCRv5_mobile_rec"

BUDGET = 50
RANDOM_SEEDS = [42, 1024, 2025]
EPOCHS = 40
BATCH = 8
IMGSZ = 640
LR0 = 0.002
PATIENCE = 10
TRAIN_SEED = 42


def _batch_stats(recs: list[ImageRecord]) -> dict[str, Any]:
    dom = Counter(r.domain for r in recs)
    lbl = Counter(rg.label for r in recs for rg in r.regions if not rg.ignore)
    boxes = [sum(1 for rg in r.regions if not rg.ignore) for r in recs]
    return {
        "images": len(recs),
        "total_active_boxes": sum(boxes),
        "mean_boxes_per_img": round(sum(boxes) / max(len(boxes), 1), 2),
        "domains": dict(dom),
        "labels": dict(lbl),
        "image_ids": [r.image_id for r in recs],
    }


def _train_and_eval(
    tag: str,
    train_recs: list[ImageRecord],
    val_recs: list[ImageRecord],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    run_dir = OUT_DIR / "runs" / tag
    eval_file = OUT_DIR / "runs" / tag / "metrics_v3_test.json"
    if eval_file.exists():
        print(f"[SKIP cached] {tag}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))

    ds_dir = run_dir / "yolo_ds"
    export_yolo_obb(train_recs, REPO_ROOT, ds_dir, split_name="train", single_class=True, class_names=["text"])
    export_yolo_obb(val_recs, REPO_ROOT, ds_dir, split_name="val", single_class=True, class_names=["text"])
    # Ensure dataset.yaml val points to val
    ds_yaml = ds_dir / "dataset.yaml"
    ds_yaml.write_text(
        f"path: {ds_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: text\n",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    print(f"\n=== Training {tag}: train={len(train_recs)} val={len(val_recs)} epochs={EPOCHS} ===", flush=True)
    best_pt = train_yolo_obb(
        dataset_yaml=ds_yaml,
        run_dir=run_dir,
        base_weights=str(REPO_ROOT / "yolo11n-obb.pt"),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        lr0=LR0,
        workers=2,
        device="0",
        patience=PATIENCE,
        amp=True,
        seed=TRAIN_SEED,
    )
    train_s = round(time.perf_counter() - t0, 1)

    metrics = run_evaluation(
        eval_manifest=EVAL_VIEW,
        repo_root=REPO_ROOT,
        cfg=cfg,
        yolo_weights=str(best_pt),
        rec_model_name=REC_NAME,
        rec_model_dir=V0_REC,
        device="cuda:0",
        out_path=eval_file,
        latency_warmup=3,
        latency_iters=20,
        run_decoupled_rec=False,
    )
    metrics["tag"] = tag
    metrics["train_images"] = len(train_recs)
    metrics["val_images"] = len(val_recs)
    metrics["train_seconds"] = train_s
    # Compute CTW merged slice (ctw1500 6 + user_feedback 30 = 36 imgs)
    bd = metrics["by_domain"]
    c6 = bd.get("ctw1500", {})
    uf = bd.get("user_feedback", {})
    c_gt = int(c6.get("gt_boxes", 0)) + int(uf.get("gt_boxes", 0))
    c_pr = int(c6.get("pred_boxes", 0)) + int(uf.get("pred_boxes", 0))
    det_tp_approx = (
        c6.get("det_recall", 0.0) * c6.get("gt_boxes", 0)
        + uf.get("det_recall", 0.0) * uf.get("gt_boxes", 0)
    )
    e2e_tp_approx = (
        c6.get("e2e_recall", 0.0) * c6.get("gt_boxes", 0)
        + uf.get("e2e_recall", 0.0) * uf.get("gt_boxes", 0)
    )
    cp = det_tp_approx / max(c_pr, 1)
    cr = det_tp_approx / max(c_gt, 1)
    ep = e2e_tp_approx / max(c_pr, 1)
    er = e2e_tp_approx / max(c_gt, 1)
    metrics["ctw_merged_36"] = {
        "images": int(c6.get("images", 0)) + int(uf.get("images", 0)),
        "gt_boxes": c_gt,
        "pred_boxes": c_pr,
        "pred_to_gt": round(c_pr / max(c_gt, 1), 3),
        "det_hmean": round(2 * cp * cr / max(cp + cr, 1e-9), 4),
        "e2e_f1": round(2 * ep * er / max(ep + er, 1e-9), 4),
    }
    save_json(metrics, eval_file)
    ov = metrics["overall"]
    print(
        f"  [{tag}] mAP50={ov['det_map50']:.4f} detH={ov['det_hmean']:.4f} e2eF1={ov['e2e_f1']:.4f} "
        f"| ctw36 detH={metrics['ctw_merged_36']['det_hmean']:.4f} e2eF1={metrics['ctw_merged_36']['e2e_f1']:.4f} "
        f"| total_text detH={bd['total_text']['det_hmean']:.4f} ({train_s}s)",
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
    v3_test = read_jsonl(V3_TEST)

    v0_ids = {r.image_id for r in (v0_train + v0_val + v0_test)}
    v3_test_ids = {r.image_id for r in v3_test}
    pool = [r for r in (v3_train + v3_val) if r.image_id not in v0_ids and r.image_id not in v3_test_ids and r.domain != "total_text"]
    pool.sort(key=lambda r: r.image_id)

    assert_no_leakage(v0_train, v3_test, context="exp_b_v0_train_vs_v3_test")
    assert_no_leakage(v0_val, v3_test, context="exp_b_v0_val_vs_v3_test")
    assert_no_leakage(pool, v3_test, context="exp_b_pool_vs_v3_test")
    print(f"Exp B pool verified: {len(pool)} non-test CTW1500/reflow candidates (budget={BUDGET})", flush=True)

    # 1. Score candidates using v0 model (exactly as real closed-loop active sampler does)
    scores_path = OUT_DIR / "candidate_scores_v0.json"
    al_cfg = {
        "weights": {
            "det_uncertainty": 0.35,
            "rec_uncertainty": 0.40,
            "geometry_difficulty": 0.15,
            "empty_or_anomaly": 0.10,
        },
        "scoring": {"extreme_aspect_ratio": 6.0, "zero_box_base_score": 0.55},
        "pseudo_labeling": {"enabled": False},
        "diversity": {"enabled": True, "phash_hamming_threshold": 6},
    }
    infer_cfg = cfg["inference"]
    pipe = SceneTextE2EPipeline(
        yolo_model_path=V0_DET,
        ppocr_rec_model_name=REC_NAME,
        ppocr_rec_model_dir=V0_REC,
        device="cuda:0",
        yolo_conf=float(infer_cfg["yolo_conf"]),
        yolo_iou=float(infer_cfg["yolo_iou"]),
        yolo_imgsz=int(infer_cfg["yolo_imgsz"]),
        rec_batch_size=int(infer_cfg["rec_batch_size"]),
    )
    scored = []
    score_rows = []
    for rec in pool:
        img_p = REPO_ROOT / rec.image_path
        pred = pipe.predict_image(img_p)
        sc = score_prediction(rec, pred.regions, al_cfg, image_abs_path=img_p, round_idx=1)
        scored.append(sc)
        score_rows.append({
            "image_id": rec.image_id,
            "uncertainty": sc.uncertainty,
            "det_uncertainty": sc.det_uncertainty,
            "rec_uncertainty": sc.rec_uncertainty,
            "geometry_difficulty": sc.geometry_difficulty,
            "empty_or_anomaly": sc.empty_or_anomaly,
            "pred_boxes": len(pred.regions),
            "gt_boxes": sum(1 for rg in rec.regions if not rg.ignore),
        })
    save_json({"al_cfg": al_cfg, "scores": score_rows}, scores_path)
    del pipe

    # Select Active batch (joint E2E U(x) + pHash diversity)
    active_sel, _ = select_batch(scored, budget=BUDGET, strategy="active", al_cfg=al_cfg, seed=42, repo_root=REPO_ROOT)
    active_recs = [c.record for c in active_sel]

    # Select Random batches (3 seeds)
    rand_batches: dict[int, list[ImageRecord]] = {}
    for sd in RANDOM_SEEDS:
        rs, _ = select_batch(scored, budget=BUDGET, strategy="random", al_cfg=al_cfg, seed=sd)
        rand_batches[sd] = [c.record for c in rs]

    # Also build baseline v0 evaluation paired with rec-v0 (control: 0 extra imgs)
    v0_ctrl_file = OUT_DIR / "runs" / "ctrl_v0_baseline" / "metrics_v3_test.json"
    v0_ctrl_file.parent.mkdir(parents=True, exist_ok=True)
    if v0_ctrl_file.exists():
        ctrl_res = json.loads(v0_ctrl_file.read_text(encoding="utf-8"))
    else:
        ctrl_res = run_evaluation(
            eval_manifest=EVAL_VIEW,
            repo_root=REPO_ROOT,
            cfg=cfg,
            yolo_weights=V0_DET,
            rec_model_name=REC_NAME,
            rec_model_dir=V0_REC,
            device="cuda:0",
            out_path=v0_ctrl_file,
            latency_warmup=3,
            latency_iters=20,
            run_decoupled_rec=False,
        )
        bd = ctrl_res["by_domain"]
        c6, uf = bd["ctw1500"], bd["user_feedback"]
        c_gt = c6["gt_boxes"] + uf["gt_boxes"]
        c_pr = c6["pred_boxes"] + uf["pred_boxes"]
        det_tp = c6["det_recall"] * c6["gt_boxes"] + uf["det_recall"] * uf["gt_boxes"]
        e2e_tp = c6["e2e_recall"] * c6["gt_boxes"] + uf["e2e_recall"] * uf["gt_boxes"]
        cp, cr = det_tp / max(c_pr, 1), det_tp / max(c_gt, 1)
        ep, er = e2e_tp / max(c_pr, 1), e2e_tp / max(c_gt, 1)
        ctrl_res["ctw_merged_36"] = {
            "images": c6["images"] + uf["images"],
            "gt_boxes": c_gt,
            "pred_boxes": c_pr,
            "pred_to_gt": round(c_pr / max(c_gt, 1), 3),
            "det_hmean": round(2 * cp * cr / max(cp + cr, 1e-9), 4),
            "e2e_f1": round(2 * ep * er / max(ep + er, 1e-9), 4),
        }
        save_json(ctrl_res, v0_ctrl_file)

    # Save selection stats
    act_u_mean = round(sum(c.uncertainty for c in active_sel) / len(active_sel), 4)
    rand_u_means = {}
    for sd in RANDOM_SEEDS:
        r_ids = {r.image_id for r in rand_batches[sd]}
        vals = [c.uncertainty for c in scored if c.record.image_id in r_ids]
        rand_u_means[str(sd)] = round(sum(vals) / len(vals), 4)

    selection_report = {
        "pool_size": len(pool),
        "budget": BUDGET,
        "active_mean_uncertainty": act_u_mean,
        "active_stats": _batch_stats(active_recs),
        "random_mean_uncertainties": rand_u_means,
        "random_stats": {str(sd): _batch_stats(rand_batches[sd]) for sd in RANDOM_SEEDS},
    }
    save_json(selection_report, OUT_DIR / "selection_stats.json")

    # 2. Train Active + 3 Random seeds with strictly identical hyperparams & val set
    active_res = _train_and_eval("active_e2e_b50", v0_train + active_recs, v0_val, cfg)
    rand_results = [
        _train_and_eval(f"random_seed{sd}_b50", v0_train + rand_batches[sd], v0_val, cfg)
        for sd in RANDOM_SEEDS
    ]

    def _agg(getter) -> dict[str, float]:
        vals = [float(getter(r)) for r in rand_results]
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "values": vals,
        }

    summary = {
        "source_eval_manifest": V3_TEST.as_posix(),
        "source_eval_sha256": sha256_file(V3_TEST),
        "config": {
            "budget": BUDGET,
            "pool_size": len(pool),
            "base_train_size": len(v0_train),
            "fixed_val_size": len(v0_val),
            "fixed_rec_eval": "rec-v0-joint-20261227_140828",
            "epochs": EPOCHS,
            "batch": BATCH,
            "imgsz": IMGSZ,
            "lr0": LR0,
            "patience": PATIENCE,
            "train_seed": TRAIN_SEED,
            "random_sampling_seeds": RANDOM_SEEDS,
        },
        "selection": selection_report,
        "ctrl_v0": {
            "overall": ctrl_res["overall"],
            "by_domain": ctrl_res["by_domain"],
            "ctw_merged_36": ctrl_res["ctw_merged_36"],
        },
        "active": {
            "overall": active_res["overall"],
            "by_domain": active_res["by_domain"],
            "ctw_merged_36": active_res["ctw_merged_36"],
            "train_seconds": active_res.get("train_seconds"),
        },
        "random_runs": [
            {
                "seed": sd,
                "overall": r["overall"],
                "by_domain": r["by_domain"],
                "ctw_merged_36": r["ctw_merged_36"],
                "train_seconds": r.get("train_seconds"),
            }
            for sd, r in zip(RANDOM_SEEDS, rand_results)
        ],
        "random_agg": {
            "det_map50": _agg(lambda r: r["overall"]["det_map50"]),
            "det_hmean": _agg(lambda r: r["overall"]["det_hmean"]),
            "det_recall": _agg(lambda r: r["overall"]["det_recall"]),
            "det_precision": _agg(lambda r: r["overall"]["det_precision"]),
            "e2e_f1": _agg(lambda r: r["overall"]["e2e_f1"]),
            "total_text_det_hmean": _agg(lambda r: r["by_domain"]["total_text"]["det_hmean"]),
            "user_feedback_det_hmean": _agg(lambda r: r["by_domain"]["user_feedback"]["det_hmean"]),
            "ctw_merged_36_det_hmean": _agg(lambda r: r["ctw_merged_36"]["det_hmean"]),
            "ctw_merged_36_e2e_f1": _agg(lambda r: r["ctw_merged_36"]["e2e_f1"]),
        },
    }
    save_json(summary, OUT_DIR / "exp_b_summary.json")
    print("ALL DONE: Exp B Active vs Random")


if __name__ == "__main__":
    main()
