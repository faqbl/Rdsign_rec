"""Final Experiments A (Evolution), D (Det x Rec Ablation & Granularity), and E1 (Annotation Effort Stats)."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/r/Projects/labelstudio")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import (
    ImageRecord,
    crop_quad,
    load_yaml,
    normalize_text,
    normalized_edit_similarity,
    read_jsonl,
    save_json,
    sha256_file,
    write_jsonl,
)
from src.eval.evaluator import run_evaluation
from src.ingest.imaging_conditions import analyze_imaging_conditions
from src.pipeline.e2e import SceneTextE2EPipeline

OUT_DIR = REPO_ROOT / "reports" / "final_experiments"
V3_TEST = REPO_ROOT / "data" / "versions" / "v3" / "manifests" / "test.jsonl"
EVAL_VIEW = OUT_DIR / "test_v3_eval_view.jsonl"


def build_eval_view() -> tuple[Path, dict[str, Any]]:
    """Build a read-only eval copy of v3/test.jsonl with uniform imaging-condition tags for all 156 images."""
    raw_records = read_jsonl(V3_TEST)
    orig_sig = [(r.image_id, r.sha256, len(r.regions)) for r in raw_records]
    enriched, summary = analyze_imaging_conditions(raw_records, REPO_ROOT)
    new_sig = [(r.image_id, r.sha256, len(r.regions)) for r in enriched]
    assert orig_sig == new_sig, "Eval view mismatch with frozen v3/test.jsonl!"
    write_jsonl(enriched, EVAL_VIEW)
    meta = {
        "source_eval_manifest": V3_TEST.as_posix(),
        "source_eval_sha256": sha256_file(V3_TEST),
        "eval_view_manifest": EVAL_VIEW.as_posix(),
        "imaging_summary": summary,
    }
    save_json(meta, OUT_DIR / "eval_view_meta.json")
    return EVAL_VIEW, meta


def eval_gt_rec_by_domain(
    records: list[ImageRecord],
    rec_model_name: str,
    rec_model_dir: str,
    yolo_stub: str,
    cfg: dict[str, Any],
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Measure decoupled GT-crop recognition accuracy split by domain (word vs line)."""
    import cv2

    infer_cfg = cfg["inference"]
    ecfg = cfg["eval"]
    pipe = SceneTextE2EPipeline(
        yolo_model_path=yolo_stub,
        ppocr_rec_model_name=rec_model_name,
        ppocr_rec_model_dir=rec_model_dir or None,
        device=device,
        yolo_conf=float(infer_cfg["yolo_conf"]),
        yolo_iou=float(infer_cfg["yolo_iou"]),
        yolo_imgsz=int(infer_cfg["yolo_imgsz"]),
        rec_batch_size=int(infer_cfg["rec_batch_size"]),
        crop_padding_ratio=float(infer_cfg["crop_padding_ratio"]),
        auto_rotate_vertical=bool(infer_cfg["auto_rotate_vertical"]),
        vertical_hw_ratio=float(infer_cfg["vertical_hw_ratio"]),
    )

    crops: list[Any] = []
    meta_rows: list[tuple[str, str]] = []  # (domain, normalized_gt)
    for rec in records:
        img = cv2.imread(str(REPO_ROOT / rec.image_path))
        if img is None:
            continue
        for reg in rec.regions:
            txt = (reg.text or "").strip()
            if reg.ignore or not txt:
                continue
            crops.append(
                crop_quad(
                    img,
                    reg.points,
                    float(infer_cfg["crop_padding_ratio"]),
                    bool(infer_cfg["auto_rotate_vertical"]),
                    float(infer_cfg["vertical_hw_ratio"]),
                )
            )
            gn = normalize_text(
                txt,
                bool(ecfg["case_sensitive"]),
                bool(ecfg["strip_whitespace"]),
                bool(ecfg["normalize_fullwidth"]),
            )
            meta_rows.append((rec.domain, gn))

    preds = pipe.recognize_crops(crops)
    stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # n, exact, ned
    for (dom, gn), (pt, _sc) in zip(meta_rows, preds):
        pn = normalize_text(
            pt,
            bool(ecfg["case_sensitive"]),
            bool(ecfg["strip_whitespace"]),
            bool(ecfg["normalize_fullwidth"]),
        )
        ex = 1.0 if pn == gn else 0.0
        sim = normalized_edit_similarity(pn, gn)
        for key in ("overall", dom):
            stats[key][0] += 1.0
            stats[key][1] += ex
            stats[key][2] += sim
        if dom in ("ctw1500", "user_feedback"):
            stats["ctw_line_merged"][0] += 1.0
            stats["ctw_line_merged"][1] += ex
            stats["ctw_line_merged"][2] += sim

    out: dict[str, Any] = {}
    for k, (n, ex_sum, ned_sum) in sorted(stats.items()):
        out[k] = {
            "lines": int(n),
            "exact_acc": round(ex_sum / n, 4) if n else 0.0,
            "one_minus_ned": round(ned_sum / n, 4) if n else 0.0,
        }
    return out


def run_exp_a_and_d(eval_view: Path, cfg: dict[str, Any]) -> None:
    paddlex = Path.home() / ".paddlex" / "official_models"
    det_v6 = str(paddlex / "PP-OCRv6_medium_det")
    det_v0 = str(REPO_ROOT / "runs/jobs/v0-joint-20261227_140828/yolo_best.pt")
    det_v1 = str(REPO_ROOT / "runs/jobs/v1-joint-20261228_023621/yolo_best.pt")
    det_v2 = str(REPO_ROOT / "runs/jobs/v2-joint-20261228_033526/yolo_best.pt")
    det_v3 = str(REPO_ROOT / "runs/jobs/v3-joint-20261228_052807/yolo_best.pt")

    rec_mob_cached = str(paddlex / "PP-OCRv5_mobile_rec")
    rec_srv_cached = str(paddlex / "PP-OCRv5_server_rec")
    rec_v0 = str(REPO_ROOT / "runs/jobs/v0-joint-20261227_140828/ppocr_rec_infer")
    rec_v1 = str(REPO_ROOT / "runs/jobs/v1-joint-20261228_023621/ppocr_rec_infer")
    rec_v2 = str(REPO_ROOT / "runs/jobs/v2-joint-w320/ppocr_rec_infer")
    rec_v3 = str(REPO_ROOT / "runs/jobs/v3-joint-20261228_052807/ppocr_rec_infer")

    # Exp A: Multi-round evolution models on locked v3/test.jsonl (156 imgs)
    exp_a_specs = [
        ("cached-ppocrv6det-v5mobile", det_v6, "PP-OCRv5_mobile_rec", rec_mob_cached, "PP-OCR baseline (cached)"),
        ("v0-joint-20261227_140828", det_v0, "PP-OCRv5_mobile_rec", rec_v0, "Round v0 (len=25, minAreaRect)"),
        ("v1-joint-20261228_023621", det_v1, "PP-OCRv5_mobile_rec", rec_v1, "Round v1 (len=25, minAreaRect)"),
        ("v2-joint-w320", det_v2, "PP-OCRv5_mobile_rec", rec_v2, "Round v2 (w320, len=38, curved)"),
        ("v3-joint-20261228_052807", det_v3, "PP-OCRv5_mobile_rec", rec_v3, "Round v3 (w320, len=38, curved)"),
    ]

    # Exp D: Det x Rec ablation matrix (extra combos not already in Exp A)
    exp_d_extra = [
        ("yolo_v3__rec_v5mob_cached", det_v3, "PP-OCRv5_mobile_rec", rec_mob_cached, "YOLO-v3 + v5_mobile cached"),
        ("yolo_v3__rec_v2_w320", det_v3, "PP-OCRv5_mobile_rec", rec_v2, "YOLO-v3 + rec-v2-w320"),
        ("yolo_v3__rec_v5srv_cached", det_v3, "PP-OCRv5_server_rec", rec_srv_cached, "YOLO-v3 + v5_server cached"),
        ("ppocrv6__rec_v2_w320", det_v6, "PP-OCRv5_mobile_rec", rec_v2, "PP-OCRv6_det + rec-v2-w320"),
        ("ppocrv6__rec_v3", det_v6, "PP-OCRv5_mobile_rec", rec_v3, "PP-OCRv6_det + rec-v3"),
        ("ppocrv6__rec_v5srv_cached", det_v6, "PP-OCRv5_server_rec", rec_srv_cached, "PP-OCRv6_det + v5_server cached"),
    ]

    eval_cache: dict[str, dict[str, Any]] = {}
    for idx, (tag, det_p, rec_name, rec_dir, desc) in enumerate(exp_a_specs + exp_d_extra, start=1):
        out_file = OUT_DIR / "eval_runs" / f"{tag}.json"
        if out_file.exists():
            print(f"[{idx}/11] Cached {tag}")
            res = json.loads(out_file.read_text(encoding="utf-8"))
        else:
            t0 = time.perf_counter()
            print(f"[{idx}/11] Evaluating {tag} ({desc}) ...", flush=True)
            res = run_evaluation(
                eval_manifest=eval_view,
                repo_root=REPO_ROOT,
                cfg=cfg,
                yolo_weights=det_p,
                rec_model_name=rec_name,
                rec_model_dir=rec_dir,
                device="cuda:0",
                out_path=out_file,
                latency_warmup=3,
                latency_iters=20,
                run_decoupled_rec=True,
            )
            res["tag"] = tag
            res["description"] = desc
            res["source_eval_manifest"] = V3_TEST.as_posix()
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            save_json(res, out_file)
            ov = res["overall"]
            print(
                f"  -> mAP50={ov['det_map50']:.4f} detH={ov['det_hmean']:.4f} "
                f"gtRec={ov['rec_gt_exact_acc']:.4f} e2eF1={ov['e2e_f1']:.4f} "
                f"p50={ov['latency_ms_p50']:.1f}ms size={ov['total_size_mb']:.2f}MB ({res['elapsed_s']}s)",
                flush=True,
            )
        eval_cache[tag] = res

    # Save Exp A structured summary
    exp_a = {
        "source_eval_manifest": V3_TEST.as_posix(),
        "source_eval_sha256": sha256_file(V3_TEST),
        "device": "cuda:0",
        "models": [
            {
                "tag": tag,
                "description": desc,
                "overall": eval_cache[tag]["overall"],
                "by_domain": eval_cache[tag]["by_domain"],
                "by_label": eval_cache[tag]["by_label"],
                "by_imaging_condition": eval_cache[tag]["by_imaging_condition"],
            }
            for tag, _, _, _, desc in exp_a_specs
        ],
    }
    save_json(exp_a, OUT_DIR / "exp_a_evolution.json")

    # Build full 2x4 matrix for Exp D + decoupled GT-rec by domain
    matrix_map = {
        ("YOLO11n-OBB v3", "v5_mobile_cached"): "yolo_v3__rec_v5mob_cached",
        ("YOLO11n-OBB v3", "rec-v2-w320"): "yolo_v3__rec_v2_w320",
        ("YOLO11n-OBB v3", "rec-v3"): "v3-joint-20261228_052807",
        ("YOLO11n-OBB v3", "v5_server_cached"): "yolo_v3__rec_v5srv_cached",
        ("PP-OCRv6_medium_det", "v5_mobile_cached"): "cached-ppocrv6det-v5mobile",
        ("PP-OCRv6_medium_det", "rec-v2-w320"): "ppocrv6__rec_v2_w320",
        ("PP-OCRv6_medium_det", "rec-v3"): "ppocrv6__rec_v3",
        ("PP-OCRv6_medium_det", "v5_server_cached"): "ppocrv6__rec_v5srv_cached",
    }
    records = read_jsonl(eval_view)
    gt_rec_by_domain: dict[str, Any] = {}
    for rec_label, rec_name, rec_dir in [
        ("v5_mobile_cached", "PP-OCRv5_mobile_rec", rec_mob_cached),
        ("rec-v0", "PP-OCRv5_mobile_rec", rec_v0),
        ("rec-v1", "PP-OCRv5_mobile_rec", rec_v1),
        ("rec-v2-w320", "PP-OCRv5_mobile_rec", rec_v2),
        ("rec-v3", "PP-OCRv5_mobile_rec", rec_v3),
        ("v5_server_cached", "PP-OCRv5_server_rec", rec_srv_cached),
    ]:
        print(f"[GT-Rec by domain] {rec_label} ...", flush=True)
        gt_rec_by_domain[rec_label] = eval_gt_rec_by_domain(records, rec_name, rec_dir, det_v3, cfg, device="cuda:0")

    exp_d = {
        "source_eval_manifest": V3_TEST.as_posix(),
        "matrix": [
            {
                "det": det_lbl,
                "rec": rec_lbl,
                "tag": tag,
                "overall": eval_cache[tag]["overall"],
                "by_domain": eval_cache[tag]["by_domain"],
            }
            for (det_lbl, rec_lbl), tag in matrix_map.items()
        ],
        "gt_rec_by_domain": gt_rec_by_domain,
    }
    save_json(exp_d, OUT_DIR / "exp_d_ablation.json")


def run_exp_e1_effort_stats() -> None:
    """Summarize pre-annotation review effort & online reflow queue statistics."""
    batches = []

    def _load(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    # Batch 0: initial_self (unlabeled_30)
    u30_sub = _load(REPO_ROOT / "data/staging/unlabeled_30/submission_summary.json")
    u30_corr = _load(REPO_ROOT / "data/staging/unlabeled_30/review_corrections.json")
    u30_n_reg = int(u30_sub.get("total_regions", 0))
    u30_ed = int(u30_sub.get("edited_regions", 0))
    u30_ign = int(u30_sub.get("ignored_regions", 0))
    batches.append({
        "batch": "unlabeled_30 (initial_self)",
        "tasks": int(u30_sub.get("annotations_submitted", 30)),
        "total_regions": u30_n_reg,
        "suspicious_reviewed": 79,
        "edited_regions": u30_ed,
        "ignored_regions": u30_ign,
        "untouched_regions": u30_n_reg - u30_ed,
        "edit_rate_pct": round(100.0 * u30_ed / max(u30_n_reg, 1), 2),
        "ignore_rate_pct": round(100.0 * u30_ign / max(u30_n_reg, 1), 2),
        "mean_rec_score": None,
        "mean_text_edit_rate_vs_raw_pred": u30_sub.get("mean_text_edit_rate_vs_raw_pred"),
        "note": u30_corr.get("note", ""),
    })

    for batch_name, dir_name in [
        ("tmp2 (reflow_49)", "reflow49_review"),
        ("tmp3 (reflow_50)", "tmp3_review"),
        ("tmp4 (reflow_50)", "tmp4_review"),
    ]:
        base = REPO_ROOT / "data/feedback_queue" / dir_name
        sub = _load(base / "submission_summary.json")
        draft = _load(base / "draft_report.json")
        n_reg = int(sub.get("total_regions_in_batch", sub.get("total_regions_in_49", 0)))
        ed = int(sub.get("edited_regions", 0))
        ign = int(sub.get("ignored_regions", 0))
        susp = int(draft.get("suspicious_count", 0))
        batches.append({
            "batch": batch_name,
            "tasks": int(sub.get("submitted_new_annotations", draft.get("tasks", 0))),
            "total_regions": n_reg,
            "suspicious_reviewed": susp,
            "suspicious_ratio_pct": round(100.0 * susp / max(n_reg, 1), 2),
            "edited_regions": ed,
            "ignored_regions": ign,
            "untouched_regions": n_reg - ed,
            "edit_rate_pct": round(100.0 * ed / max(n_reg, 1), 2),
            "ignore_rate_pct": round(100.0 * ign / max(n_reg, 1), 2),
            "mean_rec_score": draft.get("mean_rec_score"),
            "recognizer": draft.get("recognizer"),
        })

    tot_tasks = sum(b["tasks"] for b in batches)
    tot_reg = sum(b["total_regions"] for b in batches)
    tot_susp = sum(b["suspicious_reviewed"] for b in batches)
    tot_ed = sum(b["edited_regions"] for b in batches)
    tot_ign = sum(b["ignored_regions"] for b in batches)

    # Also summarize feedback queue error types grouped by active model_version
    q_path = REPO_ROOT / "data/feedback_queue/queue.jsonl"
    q_rows = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_model: dict[str, dict[str, Any]] = {}
    grouped = defaultdict(list)
    for r in q_rows:
        grouped[r.get("model_version", "unknown")].append(r)

    import re

    for mv, rows in sorted(grouped.items()):
        err_cnt: Counter[str] = Counter()
        verdicts: Counter[str] = Counter()
        ious, matched_sum, gt_sum, pred_sum, fp_sum = [], 0, 0, 0, 0
        for r in rows:
            verdicts[r.get("verdict", "unknown")] += 1
            for et in r.get("error_types", []):
                err_cnt[et] += 1
            note = str(r.get("note", ""))
            m = re.search(r"gt=(\d+)\s+pred=(\d+)\s+matched=(\d+)\s+fp=(\d+)\s+mean_iou=([0-9.]+)", note)
            if m:
                gt_sum += int(m.group(1))
                pred_sum += int(m.group(2))
                matched_sum += int(m.group(3))
                fp_sum += int(m.group(4))
                ious.append(float(m.group(5)))
        by_model[mv] = {
            "count": len(rows),
            "verdicts": dict(verdicts),
            "error_types": dict(err_cnt.most_common()),
            "parsed_gt_boxes": gt_sum,
            "parsed_pred_boxes": pred_sum,
            "parsed_matched_boxes": matched_sum,
            "parsed_fp_boxes": fp_sum,
            "parsed_mean_iou": round(sum(ious) / len(ious), 4) if ious else None,
        }

    report = {
        "batches": batches,
        "totals": {
            "tasks": tot_tasks,
            "total_regions": tot_reg,
            "suspicious_reviewed": tot_susp,
            "suspicious_ratio_pct": round(100.0 * tot_susp / max(tot_reg, 1), 2),
            "edited_regions": tot_ed,
            "ignored_regions": tot_ign,
            "untouched_regions": tot_reg - tot_ed,
            "overall_edit_rate_pct": round(100.0 * tot_ed / max(tot_reg, 1), 2),
            "overall_ignore_rate_pct": round(100.0 * tot_ign / max(tot_reg, 1), 2),
            "untouched_rate_pct": round(100.0 * (tot_reg - tot_ed) / max(tot_reg, 1), 2),
        },
        "feedback_queue_by_model_version": by_model,
    }
    save_json(report, OUT_DIR / "exp_e1_effort_stats.json")
    print("Exp E1 saved:", report["totals"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(REPO_ROOT / "configs/project.yaml")
    eval_view, meta = build_eval_view()
    print("Eval view built:", meta["imaging_summary"]["brightness"], meta["imaging_summary"]["sharpness"])
    run_exp_e1_effort_stats()
    run_exp_a_and_d(eval_view, cfg)
    print("ALL DONE: Exp A, D, E1")


if __name__ == "__main__":
    main()
