"""Supplement analysis: per-round 5-class error breakdown, evolution ledger with marginal gains,
delta-data x error-type audit, and Accuracy-vs-Latency Pareto scatter chart."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path("/home/r/Projects/labelstudio")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import (
    ImageRecord,
    load_yaml,
    normalize_text,
    polygon_iou,
    read_jsonl,
    save_json,
)
from src.eval.evaluator import _match_regions_greedy
from src.pipeline.e2e import SceneTextE2EPipeline

EXP_DIR = REPO_ROOT / "reports" / "final_experiments"
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
EVAL_VIEW = EXP_DIR / "test_v3_eval_view.jsonl"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def _analyze_error_types(
    records: list[ImageRecord],
    det_path: str,
    rec_name: str,
    rec_dir: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    infer_cfg = cfg["inference"]
    ecfg = cfg["eval"]
    pipe = SceneTextE2EPipeline(
        yolo_model_path=det_path,
        ppocr_rec_model_name=rec_name,
        ppocr_rec_model_dir=rec_dir,
        device="cuda:0",
        yolo_conf=float(infer_cfg["yolo_conf"]),
        yolo_iou=float(infer_cfg["yolo_iou"]),
        yolo_imgsz=int(infer_cfg["yolo_imgsz"]),
        rec_batch_size=int(infer_cfg["rec_batch_size"]),
        crop_padding_ratio=float(infer_cfg["crop_padding_ratio"]),
        auto_rotate_vertical=bool(infer_cfg["auto_rotate_vertical"]),
        vertical_hw_ratio=float(infer_cfg["vertical_hw_ratio"]),
    )

    counts = {
        "missed_box": 0,      # active GT unmatched at IoU>=0.5
        "box_shift": 0,       # active GT missed at 0.5 but overlaps some pred at 0.1<=IoU<0.5
        "false_positive": 0,  # pred unmatched and not ignored
        "text_error": 0,      # matched IoU>=0.5 but normalized text != GT
        "geom_error": 0,      # matched IoU>=0.5 but pred geometry label != GT label
        "exact_ok": 0,        # matched IoU>=0.5 and text == GT
    }
    by_domain_counts: dict[str, dict[str, int]] = {}
    total_gt = 0
    total_pred = 0
    matched_total = 0

    for rec in records:
        pred = pipe.predict_image(REPO_ROOT / rec.image_path)
        preds = pred.regions
        matches, ignored_preds, unmatched_gt = _match_regions_greedy(rec.regions, preds, iou_threshold=0.5)
        used_p = {p_idx for _, p_idx, _ in matches}
        dom_c = by_domain_counts.setdefault(
            rec.domain,
            {"missed_box": 0, "box_shift": 0, "false_positive": 0, "text_error": 0, "geom_error": 0, "gt": 0, "pred": 0},
        )

        valid_gt_cnt = sum(1 for r in rec.regions if not r.ignore)
        counted_pred_cnt = len(preds) - len(ignored_preds)
        total_gt += valid_gt_cnt
        total_pred += counted_pred_cnt
        matched_total += len(matches)
        dom_c["gt"] += valid_gt_cnt
        dom_c["pred"] += counted_pred_cnt

        # Unmatched GT: distinguish pure miss vs coarse box shift (0.1<=IoU<0.5)
        for g_idx in unmatched_gt:
            g = rec.regions[g_idx]
            counts["missed_box"] += 1
            dom_c["missed_box"] += 1
            best_low = max((polygon_iou(g.points, p.points) for p in preds), default=0.0)
            if best_low >= 0.1:
                counts["box_shift"] += 1
                dom_c["box_shift"] += 1

        fp_cnt = sum(1 for p_idx in range(len(preds)) if p_idx not in used_p and p_idx not in ignored_preds)
        counts["false_positive"] += fp_cnt
        dom_c["false_positive"] += fp_cnt

        for g_idx, p_idx, _iou in matches:
            g = rec.regions[g_idx]
            p = preds[p_idx]
            gn = normalize_text(g.text or "", bool(ecfg["case_sensitive"]), bool(ecfg["strip_whitespace"]), bool(ecfg["normalize_fullwidth"]))
            pn = normalize_text(p.text or "", bool(ecfg["case_sensitive"]), bool(ecfg["strip_whitespace"]), bool(ecfg["normalize_fullwidth"]))
            if gn and pn != gn:
                counts["text_error"] += 1
                dom_c["text_error"] += 1
            elif gn and pn == gn:
                counts["exact_ok"] += 1
            if p.label != g.label:
                counts["geom_error"] += 1
                dom_c["geom_error"] += 1

    return {
        "total_gt": total_gt,
        "total_pred": total_pred,
        "matched_boxes": matched_total,
        "error_counts": counts,
        "error_rates": {
            "missed_box_pct": round(100.0 * counts["missed_box"] / max(total_gt, 1), 2),
            "box_shift_subset_pct": round(100.0 * counts["box_shift"] / max(total_gt, 1), 2),
            "false_positive_pct_of_pred": round(100.0 * counts["false_positive"] / max(total_pred, 1), 2),
            "text_error_pct_of_matched": round(100.0 * counts["text_error"] / max(matched_total, 1), 2),
            "geom_error_pct_of_matched": round(100.0 * counts["geom_error"] / max(matched_total, 1), 2),
        },
        "by_domain": by_domain_counts,
    }


def _audit_data_growth_by_error() -> dict[str, Any]:
    """Join feedback queue error_types by sha256 against each dataset version's delta_new images."""
    q_path = REPO_ROOT / "data" / "feedback_queue" / "queue.jsonl"
    q_rows = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    q_by_sha = {r["sha256"]: r for r in q_rows if r.get("sha256")}

    prev_shas: set[str] = set()
    audit: list[dict[str, Any]] = []
    for ver in ("v0", "v1", "v2", "v3"):
        all_recs = (
            read_jsonl(REPO_ROOT / f"data/versions/{ver}/manifests/train.jsonl")
            + read_jsonl(REPO_ROOT / f"data/versions/{ver}/manifests/val.jsonl")
            + read_jsonl(REPO_ROOT / f"data/versions/{ver}/manifests/test.jsonl")
        )
        delta_recs = [r for r in all_recs if r.sha256 not in prev_shas]
        prev_shas.update(r.sha256 for r in all_recs)

        src_cnt: Counter[str] = Counter()
        err_cnt: Counter[str] = Counter()
        geom_cnt: Counter[str] = Counter()
        reflow_matched = 0
        for r in delta_recs:
            sc = str((r.meta or {}).get("source_category", "unknown"))
            src_cnt[sc] += 1
            for rg in r.regions:
                if not rg.ignore:
                    geom_cnt[rg.label] += 1
            qr = q_by_sha.get(r.sha256)
            if qr:
                reflow_matched += 1
                for et in qr.get("error_types", []):
                    err_cnt[str(et)] += 1

        audit.append({
            "version": ver,
            "delta_new_images": len(delta_recs),
            "source_counts": dict(src_cnt),
            "reflow_joined_in_queue": reflow_matched,
            "reflow_error_types": dict(err_cnt.most_common()),
            "new_active_boxes_by_label": dict(geom_cnt),
        })
    return {"versions": audit}


def _build_evolution_ledger() -> dict[str, Any]:
    exp_a = json.loads((EXP_DIR / "exp_a_evolution.json").read_text(encoding="utf-8"))
    ds_reg = json.loads((REPO_ROOT / "data/versions/registry.json").read_text(encoding="utf-8"))
    ds_map = {v["version"]: v for v in ds_reg["versions"]}

    rows = []
    prev_ov = None
    prev_train = 0
    for m, ds_ver in zip(exp_a["models"], [None, "v0", "v1", "v2", "v3"]):
        ov = m["overall"]
        ds = ds_map.get(ds_ver, {}) if ds_ver else {}
        tr_n = int(ds.get("train_images", 0))
        d_tr = tr_n - prev_train if ds_ver else 0
        d_map = round(ov["det_map50"] - prev_ov["det_map50"], 4) if prev_ov else None
        d_det = round(ov["det_hmean"] - prev_ov["det_hmean"], 4) if prev_ov else None
        d_e2e = round(ov["e2e_f1"] - prev_ov["e2e_f1"], 4) if prev_ov else None
        d_gtrec = round(ov["rec_gt_exact_acc"] - prev_ov["rec_gt_exact_acc"], 4) if prev_ov else None
        rows.append({
            "dataset_version": ds_ver or "pretrained",
            "model_version": m["tag"],
            "train_images": tr_n,
            "delta_train": d_tr,
            "reflow_total": int(ds.get("source_counts", {}).get("online_reflow", 0)) if ds_ver else 0,
            "det_map50": ov["det_map50"],
            "det_hmean": ov["det_hmean"],
            "rec_gt_exact_acc": ov["rec_gt_exact_acc"],
            "e2e_f1": ov["e2e_f1"],
            "latency_ms_p50": ov["latency_ms_p50"],
            "total_size_mb": ov["total_size_mb"],
            "delta_det_map50": d_map,
            "delta_det_hmean": d_det,
            "delta_rec_gt_exact_acc": d_gtrec,
            "delta_e2e_f1": d_e2e,
            "marginal_e2e_f1_per_100_train": round(d_e2e / d_tr * 100.0, 4) if (d_e2e is not None and d_tr > 0) else None,
            "marginal_map50_per_100_train": round(d_map / d_tr * 100.0, 4) if (d_map is not None and d_tr > 0) else None,
        })
        prev_ov = ov
        prev_train = tr_n if ds_ver else 0
    return {"ledger": rows}


def _plot_fig7_error_evolution(err_data: list[dict[str, Any]]) -> None:
    labels = [x["short"] for x in err_data]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    ax = axes[0]
    keys = [
        ("missed_box", "Missed GT (IoU<0.5)", "#d62728"),
        ("false_positive", "False Positive (extra pred)", "#ff7f0e"),
        ("text_error", "Text Error (matched box)", "#1f77b4"),
        ("geom_error", "Geometry Label Error", "#9467bd"),
    ]
    w = 0.2
    for i, (k, nm, col) in enumerate(keys):
        vals = [d["error_counts"][k] for d in err_data]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=nm, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            if i in (0, 1, 2):
                ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, 1080)
    ax.set_ylabel("Error Count (n=156 imgs, 1,306 GT boxes)")
    ax.set_title("(a) 5-Class Error Count Evolution (v3 Locked Test)")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, frameon=True)

    # Panel 2: Normalized rates (plus box_shift subset of missed_box)
    ax = axes[1]
    rate_series = [
        ("Missed GT %", "missed_box_pct", "#d62728", "o"),
        ("  incl. Box Shift (0.1<=IoU<0.5) %", "box_shift_subset_pct", "#8c564b", "^"),
        ("FP % of Pred", "false_positive_pct_of_pred", "#ff7f0e", "s"),
        ("Text Err % of Matched", "text_error_pct_of_matched", "#1f77b4", "D"),
    ]
    for nm, k, col, mk in rate_series:
        vals = [d["error_rates"][k] for d in err_data]
        ax.plot(x, vals, marker=mk, linewidth=2.1, markersize=6, color=col, label=nm)
        dy = 10 if k == "false_positive_pct_of_pred" else (-13 if k == "text_error_pct_of_matched" else 8)
        ax.annotate(f"{vals[-1]:.1f}%", (x[-1], vals[-1]), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.6, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("(b) Error Rates Trajectory across Rounds")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_error_type_evolution.png", bbox_inches="tight")
    plt.close(fig)


def _plot_fig8_pareto() -> None:
    exp_a = json.loads((EXP_DIR / "exp_a_evolution.json").read_text(encoding="utf-8"))
    exp_d = json.loads((EXP_DIR / "exp_d_ablation.json").read_text(encoding="utf-8"))
    exp_c = json.loads((EXP_DIR / "exp_c_lightweight.json").read_text(encoding="utf-8"))

    pts = []
    # Evolution models from Exp A
    a_map = {
        "cached-ppocrv6det-v5mobile": ("PP-OCR Base", "#7f7f7f", "s"),
        "v0-joint-20261227_140828": ("v0-joint", "#9ecae1", "o"),
        "v1-joint-20261228_023621": ("v1-joint", "#6baed6", "o"),
        "v2-joint-w320": ("v2-w320", "#3182bd", "o"),
        "v3-joint-20261228_052807": ("v3-joint (PT)", "#08519c", "o"),
    }
    for m in exp_a["models"]:
        nm, col, mk = a_map[m["tag"]]
        o = m["overall"]
        pts.append((nm, o["latency_ms_p50"], o["e2e_f1"], o["det_map50"], o["total_size_mb"], col, mk))

    # High-accuracy server rec combo from Exp D
    srv = next(x for x in exp_d["matrix"] if x["tag"] == "yolo_v3__rec_v5srv_cached")["overall"]
    pts.append(("v3+v5_server\n(86.6MB)", srv["latency_ms_p50"], srv["e2e_f1"], srv["det_map50"], srv["total_size_mb"], "#9467bd", "^"))

    # ONNX variants from Exp C (ORT-CUDA)
    c_map = {
        "v3-yolo-onnx-fp32": ("v3 ONNX FP32", "#ff7f0e", "D"),
        "v3-yolo-onnx-fp16": ("v3 ONNX FP16*", "#2ca02c", "D"),
        "v3-yolo-onnx-int8": ("v3 ONNX INT8", "#d62728", "D"),
    }
    for item in exp_c["results"]:
        vid = item["variant"]["version_id"]
        if vid not in c_map:
            continue
        nm, col, mk = c_map[vid]
        o = (item.get("gpu_ort_cuda") or item.get("gpu"))["overall"]
        pts.append((nm, o["latency_ms_p50"], o["e2e_f1"], o["det_map50"], o["total_size_mb"], col, mk))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    offsets_e2e = {
        "PP-OCR Base": (-2, -16, "center"),
        "v0-joint": (4, -15, "left"),
        "v1-joint": (-2, -15, "center"),
        "v2-w320": (6, -12, "left"),
        "v3-joint (PT)": (-6, 10, "right"),
        "v3+v5_server\n(86.6MB)": (-4, -22, "center"),
        "v3 ONNX FP32": (6, -12, "left"),
        "v3 ONNX FP16*": (6, 9, "left"),
        "v3 ONNX INT8": (-4, -16, "center"),
    }
    for ax, y_idx, ylabel, title, ylim in [
        (axes[0], 2, "E2E F1 (higher is better)", "(a) E2E F1 vs GPU P50 Latency", (0.21, 0.415)),
        (axes[1], 3, "Det mAP@0.5 (higher is better)", "(b) Det mAP@0.5 vs GPU P50 Latency", (0.28, 0.525)),
    ]:
        for p in pts:
            nm, lat, e2e, mp, sz, col, mk = p
            size_px = max(70, min(320, sz * 2.8))
            ax.scatter(lat, p[y_idx], s=size_px, color=col, marker=mk, edgecolor="black", linewidth=0.7, alpha=0.88, zorder=4)
            dx, dy, ha = offsets_e2e.get(nm, (5, 7, "left"))
            if y_idx == 3:
                offsets_map = {
                    "v3-joint (PT)": (-10, 4, "right"),
                    "v3 ONNX FP16*": (2, 22, "center"),
                    "v3 ONNX FP32": (10, 8, "left"),
                    "v2-w320": (10, -10, "left"),
                    "v3+v5_server\n(86.6MB)": (0, 12, "center"),
                    "v1-joint": (-8, -4, "right"),
                    "v0-joint": (8, -10, "left"),
                    "v3 ONNX INT8": (-4, -17, "center"),
                    "PP-OCR Base": (-2, -18, "center"),
                }
                dx, dy, ha = offsets_map.get(nm, (dx, dy, ha))
            ax.annotate(nm, (lat, p[y_idx]), textcoords="offset points", xytext=(dx, dy), fontsize=7.1, ha=ha)
        ax.set_xlabel("End-to-End GPU P50 Latency (ms, lower is better)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(22, 70)
        ax.set_ylim(*ylim)
        ax.set_title(title)

    fig.suptitle("Accuracy–Latency Tradeoff (marker area ∝ total model size MB; * = recommended lightweight)", fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_accuracy_latency_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_yaml(REPO_ROOT / "configs/project.yaml")
    records = read_jsonl(EVAL_VIEW)
    paddlex = Path.home() / ".paddlex" / "official_models"

    specs = [
        ("cached-ppocrv6det-v5mobile", "PP-OCR\nBase", str(paddlex / "PP-OCRv6_medium_det"), "PP-OCRv5_mobile_rec", str(paddlex / "PP-OCRv5_mobile_rec")),
        ("v0-joint-20261227_140828", "v0\n(390)", str(REPO_ROOT / "runs/jobs/v0-joint-20261227_140828/yolo_best.pt"), "PP-OCRv5_mobile_rec", str(REPO_ROOT / "runs/jobs/v0-joint-20261227_140828/ppocr_rec_infer")),
        ("v1-joint-20261228_023621", "v1\n(799)", str(REPO_ROOT / "runs/jobs/v1-joint-20261228_023621/yolo_best.pt"), "PP-OCRv5_mobile_rec", str(REPO_ROOT / "runs/jobs/v1-joint-20261228_023621/ppocr_rec_infer")),
        ("v2-joint-w320", "v2-w320\n(849)", str(REPO_ROOT / "runs/jobs/v2-joint-20261228_033526/yolo_best.pt"), "PP-OCRv5_mobile_rec", str(REPO_ROOT / "runs/jobs/v2-joint-w320/ppocr_rec_infer")),
        ("v3-joint-20261228_052807", "v3\n(899)", str(REPO_ROOT / "runs/jobs/v3-joint-20261228_052807/yolo_best.pt"), "PP-OCRv5_mobile_rec", str(REPO_ROOT / "runs/jobs/v3-joint-20261228_052807/ppocr_rec_infer")),
    ]
    err_data = []
    for tag, short, det_p, rec_name, rec_dir in specs:
        print(f"Error-type breakdown: {tag} ...", flush=True)
        res = _analyze_error_types(records, det_p, rec_name, rec_dir, cfg)
        res["tag"] = tag
        res["short"] = short
        err_data.append(res)
        print(" ", res["error_counts"], res["error_rates"], flush=True)

    ledger = _build_evolution_ledger()
    audit = _audit_data_growth_by_error()

    save_json({"models": err_data}, EXP_DIR / "supplement_error_types.json")
    save_json(ledger, EXP_DIR / "supplement_evolution_ledger.json")
    save_json(audit, EXP_DIR / "supplement_data_growth_audit.json")

    _plot_fig7_error_evolution(err_data)
    _plot_fig8_pareto()
    print("DONE: Supplement error types, ledger, audit, fig7 & fig8")


if __name__ == "__main__":
    main()
