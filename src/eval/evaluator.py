"""Unified quantitative evaluator for YOLO-OBB + PP-OCRv5 end-to-end metrics.

Reports:
  - Detection: `det_map50` (AP@IoU=0.50 over ranked predictions), `det_precision`, `det_recall`, `det_hmean`
  - Matched recognition: `rec_exact_acc`, `rec_1_minus_ned`
  - Decoupled GT-crop recognition: `rec_gt_exact_acc`, `rec_gt_1_minus_ned`
  - End-to-End: `e2e_precision`, `e2e_recall`, `e2e_f1`, `e2e_1_minus_ned`
  - Performance & footprint: `latency_ms_mean`, `latency_ms_p50`, `latency_ms_p95`, `det_size_mb`, `rec_size_mb`, `total_size_mb`
  - Slices: `by_domain`, `by_label`, `by_imaging_condition`
  - Regression gate helper: `compute_metric_delta(candidate, baseline)`
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from src.common import (
    ImageRecord,
    TextRegion,
    crop_quad,
    ensure_frozen_integrity,
    load_yaml,
    normalize_text,
    normalized_edit_similarity,
    polygon_iou,
    read_jsonl,
    save_json,
)


def _path_size_mb(path_str: str | None) -> float:
    if not path_str:
        return 0.0
    p = Path(path_str)
    if p.is_file():
        return round(p.stat().st_size / (1024 * 1024), 2)
    if p.is_dir():
        total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return round(total / (1024 * 1024), 2)
    return 0.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _match_regions_greedy(
    gt_regions: list[TextRegion],
    pred_regions: list[TextRegion],
    iou_threshold: float,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Greedy IoU matching between non-ignore GT and predicted regions."""
    valid_gt = [(i, r) for i, r in enumerate(gt_regions) if not r.ignore]
    ignore_gt = [r for r in gt_regions if r.ignore]

    pairs: list[tuple[float, int, int]] = []
    for g_idx, g in valid_gt:
        for p_idx, p in enumerate(pred_regions):
            iou = polygon_iou(g.points, p.points)
            if iou >= iou_threshold:
                pairs.append((iou, g_idx, p_idx))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, g_idx, p_idx in pairs:
        if g_idx in used_g or p_idx in used_p:
            continue
        used_g.add(g_idx)
        used_p.add(p_idx)
        matches.append((g_idx, p_idx, iou))

    ignored_preds: set[int] = set()
    for p_idx, p in enumerate(pred_regions):
        if p_idx in used_p:
            continue
        if any(polygon_iou(ig.points, p.points) >= iou_threshold for ig in ignore_gt):
            ignored_preds.add(p_idx)

    unmatched_gt = {g_idx for g_idx, _ in valid_gt if g_idx not in used_g}
    return matches, ignored_preds, unmatched_gt


def compute_detection_map50(
    gt_records: list[ImageRecord],
    preds_by_id: dict[str, list[TextRegion]],
    iou_threshold: float = 0.5,
) -> float:
    """Compute single-class polygon AP@IoU=iou_threshold (all-point PR interpolation)."""
    total_gt = 0
    all_preds: list[tuple[float, str, TextRegion]] = []
    gt_by_id: dict[str, tuple[list[TextRegion], list[TextRegion]]] = {}

    for rec in gt_records:
        valid = [r for r in rec.regions if not r.ignore]
        ignored = [r for r in rec.regions if r.ignore]
        gt_by_id[rec.image_id] = (valid, ignored)
        total_gt += len(valid)
        for p in preds_by_id.get(rec.image_id, []):
            score = float(p.det_score) if p.det_score is not None else 0.5
            all_preds.append((score, rec.image_id, p))

    if total_gt == 0 or not all_preds:
        return 0.0

    all_preds.sort(key=lambda x: x[0], reverse=True)
    matched_flags: dict[str, list[bool]] = {img_id: [False] * len(v) for img_id, (v, _) in gt_by_id.items()}

    tps: list[float] = []
    fps: list[float] = []
    for _score, img_id, pred in all_preds:
        valid_gt, ignored_gt = gt_by_id[img_id]
        best_iou = 0.0
        best_idx = -1
        for i, g in enumerate(valid_gt):
            if matched_flags[img_id][i]:
                continue
            iou = polygon_iou(g.points, pred.points)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched_flags[img_id][best_idx] = True
            tps.append(1.0)
            fps.append(0.0)
        elif any(polygon_iou(ig.points, pred.points) >= iou_threshold for ig in ignored_gt):
            continue
        else:
            tps.append(0.0)
            fps.append(1.0)

    if not tps:
        return 0.0

    cum_tp = 0.0
    cum_fp = 0.0
    recalls: list[float] = [0.0]
    precisions: list[float] = [1.0]
    for tp, fp in zip(tps, fps):
        cum_tp += tp
        cum_fp += fp
        recalls.append(cum_tp / total_gt)
        precisions.append(cum_tp / max(cum_tp + cum_fp, 1e-9))
    recalls.append(1.0)
    precisions.append(0.0)

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    ap = 0.0
    for i in range(1, len(recalls)):
        if recalls[i] != recalls[i - 1]:
            ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return round(float(ap), 4)


def evaluate_predictions(
    gt_records: list[ImageRecord],
    preds_by_id: dict[str, list[TextRegion]],
    iou_threshold: float = 0.5,
    case_sensitive: bool = False,
    strip_whitespace: bool = True,
    normalize_fullwidth: bool = True,
    decoupled_rec_metrics: dict[str, float] | None = None,
    latency_stats: dict[str, float] | None = None,
    size_stats: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute Det mAP@0.5/Hmean, Rec Acc/1-NED, E2E F1/1-NED, and imaging slices."""

    def _norm(s: str) -> str:
        return normalize_text(s, case_sensitive, strip_whitespace, normalize_fullwidth)

    def _init_bucket() -> dict[str, float]:
        return {
            "images": 0.0,
            "gt_valid": 0.0,
            "gt_text_valid": 0.0,
            "pred_counted": 0.0,
            "det_tp": 0.0,
            "e2e_tp": 0.0,
            "rec_exact_sum": 0.0,
            "rec_ned_sum": 0.0,
            "e2e_ned_sum": 0.0,
        }

    overall = _init_bucket()
    by_domain: dict[str, dict[str, float]] = defaultdict(_init_bucket)
    by_imaging: dict[str, dict[str, float]] = defaultdict(_init_bucket)
    by_label: dict[str, dict[str, float]] = defaultdict(lambda: {"gt": 0.0, "det_tp": 0.0, "e2e_tp": 0.0, "ned_sum": 0.0})

    for rec in gt_records:
        preds = preds_by_id.get(rec.image_id, [])
        matches, ignored_preds, _ = _match_regions_greedy(rec.regions, preds, iou_threshold)
        gt_valid_cnt = sum(1 for r in rec.regions if not r.ignore)
        gt_text_cnt = sum(1 for r in rec.regions if not r.ignore and (r.text or "").strip())
        pred_counted_cnt = len(preds) - len(ignored_preds)

        im = rec.meta.get("imaging", {})
        imaging_keys = []
        for field_name in ("brightness_bucket", "sharpness_bucket", "contrast_bucket", "geometry_bucket"):
            val = im.get(field_name)
            if val:
                imaging_keys.append(f"{field_name}:{val}")

        buckets = [overall, by_domain[rec.domain]] + [by_imaging[k] for k in imaging_keys]
        for bucket in buckets:
            bucket["images"] += 1
            bucket["gt_valid"] += gt_valid_cnt
            bucket["gt_text_valid"] += gt_text_cnt
            bucket["pred_counted"] += pred_counted_cnt
            bucket["det_tp"] += len(matches)

        for g_idx, p_idx, _iou in matches:
            g = rec.regions[g_idx]
            p = preds[p_idx]
            has_gt_text = bool((g.text or "").strip())
            gn = _norm(g.text)
            pn = _norm(p.text)
            exact = 1.0 if (has_gt_text and gn == pn) else 0.0
            sim = normalized_edit_similarity(pn, gn) if has_gt_text else 0.0

            for bucket in buckets:
                if has_gt_text:
                    bucket["rec_exact_sum"] += exact
                    bucket["rec_ned_sum"] += sim
                    bucket["e2e_tp"] += exact
                    bucket["e2e_ned_sum"] += sim

            by_label[g.label]["det_tp"] += 1
            if has_gt_text:
                by_label[g.label]["e2e_tp"] += exact
                by_label[g.label]["ned_sum"] += sim

        for r in rec.regions:
            if not r.ignore:
                by_label[r.label]["gt"] += 1

    map50 = compute_detection_map50(gt_records, preds_by_id, iou_threshold=iou_threshold)

    def _finalize(b: dict[str, float], include_map50: float | None = None) -> dict[str, float]:
        gt = b["gt_valid"]
        gt_txt = b["gt_text_valid"]
        pr = b["pred_counted"]
        det_tp = b["det_tp"]
        e2e_tp = b["e2e_tp"]

        det_p = det_tp / pr if pr > 0 else 0.0
        det_r = det_tp / gt if gt > 0 else 0.0
        det_h = (2 * det_p * det_r / (det_p + det_r)) if (det_p + det_r) > 0 else 0.0

        rec_acc = b["rec_exact_sum"] / det_tp if (det_tp > 0 and gt_txt > 0) else 0.0
        rec_ned = b["rec_ned_sum"] / det_tp if (det_tp > 0 and gt_txt > 0) else 0.0

        e2e_p = e2e_tp / pr if pr > 0 else 0.0
        e2e_r = e2e_tp / gt_txt if gt_txt > 0 else 0.0
        e2e_f1 = (2 * e2e_p * e2e_r / (e2e_p + e2e_r)) if (e2e_p + e2e_r) > 0 else 0.0
        e2e_ned = b["e2e_ned_sum"] / gt_txt if gt_txt > 0 else 0.0

        out: dict[str, float] = {
            "images": int(b["images"]),
            "gt_boxes": int(gt),
            "pred_boxes": int(pr),
            "det_precision": round(det_p, 4),
            "det_recall": round(det_r, 4),
            "det_hmean": round(det_h, 4),
            "rec_exact_acc": round(rec_acc, 4),
            "rec_1_minus_ned": round(rec_ned, 4),
            "e2e_precision": round(e2e_p, 4),
            "e2e_recall": round(e2e_r, 4),
            "e2e_f1": round(e2e_f1, 4),
            "e2e_1_minus_ned": round(e2e_ned, 4),
        }
        if include_map50 is not None:
            out["det_map50"] = include_map50
        return out

    overall_dict = _finalize(overall, include_map50=map50)
    if decoupled_rec_metrics:
        overall_dict.update(decoupled_rec_metrics)
    if latency_stats:
        overall_dict.update(latency_stats)
    if size_stats:
        overall_dict.update(size_stats)

    label_metrics: dict[str, dict[str, float]] = {}
    for lbl, b in sorted(by_label.items()):
        gt = b["gt"]
        label_metrics[lbl] = {
            "gt_boxes": int(gt),
            "det_recall": round(b["det_tp"] / gt, 4) if gt > 0 else 0.0,
            "e2e_recall": round(b["e2e_tp"] / gt, 4) if gt > 0 else 0.0,
            "e2e_1_minus_ned": round(b["ned_sum"] / gt, 4) if gt > 0 else 0.0,
        }

    return {
        "overall": overall_dict,
        "by_domain": {d: _finalize(b) for d, b in sorted(by_domain.items())},
        "by_label": label_metrics,
        "by_imaging_condition": {k: _finalize(b) for k, b in sorted(by_imaging.items())},
    }


def evaluate_decoupled_gt_recognition(
    gt_records: list[ImageRecord],
    repo_root: Path,
    recognize_fn: Callable[[list[Any]], list[tuple[str, float]]],
    case_sensitive: bool = False,
    strip_whitespace: bool = True,
    normalize_fullwidth: bool = True,
    padding_ratio: float = 0.05,
    auto_rotate_vertical: bool = True,
    vertical_hw_ratio: float = 1.5,
) -> dict[str, float]:
    """Measure recognition accuracy strictly on GT text crops (decoupled from detector errors)."""
    import cv2

    crops: list[Any] = []
    gts: list[str] = []
    for rec in gt_records:
        img = cv2.imread(str(repo_root / rec.image_path))
        if img is None:
            continue
        for reg in rec.regions:
            txt = (reg.text or "").strip()
            if reg.ignore or not txt:
                continue
            crops.append(crop_quad(img, reg.points, padding_ratio, auto_rotate_vertical, vertical_hw_ratio))
            gts.append(normalize_text(txt, case_sensitive, strip_whitespace, normalize_fullwidth))

    if not crops:
        return {"rec_gt_lines": 0, "rec_gt_exact_acc": 0.0, "rec_gt_1_minus_ned": 0.0}

    preds = recognize_fn(crops)
    exact_sum = 0.0
    ned_sum = 0.0
    for gt_norm, (pred_txt, _score) in zip(gts, preds):
        pn = normalize_text(pred_txt, case_sensitive, strip_whitespace, normalize_fullwidth)
        if pn == gt_norm:
            exact_sum += 1.0
        ned_sum += normalized_edit_similarity(pn, gt_norm)

    n = len(gts)
    return {
        "rec_gt_lines": n,
        "rec_gt_exact_acc": round(exact_sum / n, 4),
        "rec_gt_1_minus_ned": round(ned_sum / n, 4),
    }


def compute_metric_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    """Compute Δ metrics (candidate - baseline) for promotion/rollback gating."""
    keys = (
        "det_map50",
        "det_hmean",
        "rec_gt_exact_acc",
        "rec_exact_acc",
        "e2e_f1",
        "e2e_1_minus_ned",
        "latency_ms_p50",
        "total_size_mb",
    )
    delta: dict[str, float | None] = {}
    for k in keys:
        cv = candidate.get(k)
        bv = baseline.get(k)
        if isinstance(cv, (int, float)) and isinstance(bv, (int, float)):
            delta[f"delta_{k}"] = round(float(cv) - float(bv), 4)
        else:
            delta[f"delta_{k}"] = None
    return delta


def run_evaluation(
    eval_manifest: Path,
    repo_root: Path,
    cfg: dict[str, Any],
    yolo_weights: str,
    rec_model_name: str,
    rec_model_dir: str | None,
    device: str = "cpu",
    out_path: Path | None = None,
    sha_path: Path | None = None,
    latency_warmup: int = 3,
    latency_iters: int = 20,
    run_decoupled_rec: bool = True,
) -> dict[str, Any]:
    from src.pipeline.e2e import SceneTextE2EPipeline

    frozen_sha = ensure_frozen_integrity(eval_manifest, sha_path) if sha_path else None
    gt_records = read_jsonl(eval_manifest)
    if not gt_records:
        raise RuntimeError(f"Empty eval manifest: {eval_manifest}")

    infer_cfg = cfg["inference"]
    pipe = SceneTextE2EPipeline(
        yolo_model_path=yolo_weights,
        ppocr_rec_model_name=rec_model_name,
        ppocr_rec_model_dir=rec_model_dir,
        device=device,
        yolo_conf=float(infer_cfg["yolo_conf"]),
        yolo_iou=float(infer_cfg["yolo_iou"]),
        yolo_imgsz=int(infer_cfg["yolo_imgsz"]),
        rec_batch_size=int(infer_cfg["rec_batch_size"]),
        crop_padding_ratio=float(infer_cfg["crop_padding_ratio"]),
        auto_rotate_vertical=bool(infer_cfg["auto_rotate_vertical"]),
        vertical_hw_ratio=float(infer_cfg["vertical_hw_ratio"]),
    )

    sample_paths = [repo_root / r.image_path for r in gt_records]
    for i in range(min(latency_warmup, len(sample_paths))):
        pipe.predict_image(sample_paths[i])

    preds_by_id: dict[str, list[TextRegion]] = {}
    latencies_ms: list[float] = []
    for rec, img_p in zip(gt_records, sample_paths):
        t0 = time.perf_counter()
        pred = pipe.predict_image(img_p)
        dt = (time.perf_counter() - t0) * 1000.0
        preds_by_id[rec.image_id] = pred.regions
        latencies_ms.append(dt)

    extra_idx = 0
    while len(latencies_ms) < max(latency_iters, 1) and sample_paths:
        p = sample_paths[extra_idx % len(sample_paths)]
        t0 = time.perf_counter()
        pipe.predict_image(p)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        extra_idx += 1

    latency_stats = {
        "latency_ms_mean": round(sum(latencies_ms) / max(len(latencies_ms), 1), 2),
        "latency_ms_p50": round(_percentile(latencies_ms, 0.50), 2),
        "latency_ms_p95": round(_percentile(latencies_ms, 0.95), 2),
        "latency_ms": round(_percentile(latencies_ms, 0.50), 2),
        "eval_device": device,
    }

    det_mb = _path_size_mb(yolo_weights)
    rec_mb = _path_size_mb(rec_model_dir)
    size_stats = {
        "det_size_mb": det_mb,
        "rec_size_mb": rec_mb,
        "total_size_mb": round(det_mb + rec_mb, 2),
    }

    ecfg = cfg["eval"]
    decoupled: dict[str, float] | None = None
    if run_decoupled_rec:
        decoupled = evaluate_decoupled_gt_recognition(
            gt_records=gt_records,
            repo_root=repo_root,
            recognize_fn=pipe.recognize_crops,
            case_sensitive=bool(ecfg["case_sensitive"]),
            strip_whitespace=bool(ecfg["strip_whitespace"]),
            normalize_fullwidth=bool(ecfg["normalize_fullwidth"]),
            padding_ratio=float(infer_cfg["crop_padding_ratio"]),
            auto_rotate_vertical=bool(infer_cfg["auto_rotate_vertical"]),
            vertical_hw_ratio=float(infer_cfg["vertical_hw_ratio"]),
        )

    metrics = evaluate_predictions(
        gt_records=gt_records,
        preds_by_id=preds_by_id,
        iou_threshold=float(ecfg["iou_threshold"]),
        case_sensitive=bool(ecfg["case_sensitive"]),
        strip_whitespace=bool(ecfg["strip_whitespace"]),
        normalize_fullwidth=bool(ecfg["normalize_fullwidth"]),
        decoupled_rec_metrics=decoupled,
        latency_stats=latency_stats,
        size_stats=size_stats,
    )
    metrics["eval_manifest"] = eval_manifest.as_posix()
    if frozen_sha:
        metrics["eval_frozen_sha256"] = frozen_sha
    if out_path:
        save_json(metrics, out_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO-OBB + PP-OCRv5 on a locked eval manifest")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--eval-manifest", default=None, help="Explicit test JSONL manifest path")
    parser.add_argument("--yolo-weights", default=None)
    parser.add_argument("--rec-model-dir", default=None)
    parser.add_argument("--rec-model-name", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--latency-warmup", type=int, default=3)
    parser.add_argument("--latency-iters", type=int, default=20)
    parser.add_argument("--skip-decoupled-rec", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from src.pipeline.e2e import resolve_active_model_config

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    eval_path = Path(args.eval_manifest) if args.eval_manifest else (repo_root / cfg["paths"]["eval_frozen"])
    sha_path = (repo_root / cfg["paths"]["eval_frozen_sha256"]) if not args.eval_manifest else None

    active = resolve_active_model_config(repo_root / cfg["paths"]["active_model_meta"])
    metrics = run_evaluation(
        eval_manifest=eval_path,
        repo_root=repo_root,
        cfg=cfg,
        yolo_weights=args.yolo_weights or active["yolo_model_path"],
        rec_model_name=args.rec_model_name or active["ppocr_rec_model_name"],
        rec_model_dir=args.rec_model_dir if args.rec_model_dir is not None else active["ppocr_rec_model_dir"],
        device=args.device,
        out_path=Path(args.out),
        sha_path=sha_path,
        latency_warmup=args.latency_warmup,
        latency_iters=args.latency_iters,
        run_decoupled_rec=not args.skip_decoupled_rec,
    )
    print(f"Evaluation complete -> {args.out}: {metrics['overall']}")


if __name__ == "__main__":
    main()
