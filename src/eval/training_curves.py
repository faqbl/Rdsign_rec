"""Parse per-epoch/step YOLO-OBB and PP-OCRv5_mobile_rec logs into curves PNG + JSON."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from src.common import save_json

_REC_STEP_RE = re.compile(
    r"epoch:\s*\[(?P<epoch>\d+)/(?P<total_epochs>\d+)\],\s*global_step:\s*(?P<step>\d+),\s*"
    r"lr:\s*(?P<lr>[0-9.eE+-]+),\s*acc:\s*(?P<acc>[0-9.eE+-]+),\s*norm_edit_dis:\s*(?P<ned>[0-9.eE+-]+),\s*"
    r"(?:CTCLoss:\s*(?P<ctc>[0-9.eE+-]+),\s*)?(?:NRTRLoss:\s*(?P<nrtr>[0-9.eE+-]+),\s*)?loss:\s*(?P<loss>[0-9.eE+-]+)"
)
_REC_EVAL_RE = re.compile(
    r"cur metric,\s*acc:\s*(?P<acc>[0-9.eE+-]+),\s*norm_edit_dis:\s*(?P<ned>[0-9.eE+-]+)"
)


def parse_yolo_results_csv(csv_path: Path) -> dict[str, list[float]]:
    if not csv_path.exists():
        return {}
    cols: dict[str, list[float]] = {}
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            for k, v in cleaned.items():
                try:
                    val = float(v)
                except ValueError:
                    continue
                cols.setdefault(k, []).append(val)
    return cols


def parse_ppocr_rec_log(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {"train": {}, "eval": {}}

    train_series: dict[str, list[float]] = {
        "step": [],
        "epoch": [],
        "lr": [],
        "acc": [],
        "norm_edit_dis": [],
        "ctc_loss": [],
        "nrtr_loss": [],
        "loss": [],
    }
    eval_series: dict[str, list[float]] = {"step": [], "acc": [], "norm_edit_dis": []}
    last_step = 0.0

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _REC_STEP_RE.search(line)
            if m:
                step = float(m.group("step"))
                last_step = step
                train_series["step"].append(step)
                train_series["epoch"].append(float(m.group("epoch")))
                train_series["lr"].append(float(m.group("lr")))
                train_series["acc"].append(float(m.group("acc")))
                train_series["norm_edit_dis"].append(float(m.group("ned")))
                train_series["ctc_loss"].append(float(m.group("ctc")) if m.group("ctc") is not None else float("nan"))
                train_series["nrtr_loss"].append(float(m.group("nrtr")) if m.group("nrtr") is not None else float("nan"))
                train_series["loss"].append(float(m.group("loss")))
                continue
            em = _REC_EVAL_RE.search(line)
            if em:
                eval_series["step"].append(last_step)
                eval_series["acc"].append(float(em.group("acc")))
                eval_series["norm_edit_dis"].append(float(em.group("ned")))

    return {"train": train_series, "eval": eval_series}


def generate_training_curves(
    run_dir: Path,
    final_metrics: dict[str, Any] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    baseline_version: str = "",
    extra_rec_log_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Parse training logs/CSVs under `run_dir` and persist curves PNG + JSON for review."""
    curves_dir = run_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    png_path = curves_dir / "training_curves.png"
    json_path = curves_dir / "training_curves_data.json"

    yolo_csv = run_dir / "yolo_obb" / "results.csv"
    yolo_data = parse_yolo_results_csv(yolo_csv)

    rec_data = parse_ppocr_rec_log(run_dir / "train.log")
    if not rec_data["train"].get("step") and extra_rec_log_paths:
        for alt in extra_rec_log_paths:
            cand = parse_ppocr_rec_log(alt)
            if cand["train"].get("step"):
                rec_data = cand
                break

    payload: dict[str, Any] = {
        "run_id": run_dir.name,
        "yolo": yolo_data,
        "ppocr_rec": rec_data,
        "final_test_metrics": final_metrics or {},
        "baseline_version": baseline_version,
        "baseline_metrics": baseline_metrics or {},
        "curves_png": png_path.as_posix(),
    }
    save_json(payload, json_path)

    has_yolo = bool(yolo_data.get("epoch"))
    has_rec = bool(rec_data["train"].get("step"))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.suptitle(f"Training & Eval Curves — {run_dir.name}", fontsize=13, fontweight="bold")

        # Panel 1: YOLO Losses
        ax = axes[0, 0]
        if has_yolo:
            ep = yolo_data["epoch"]
            for key, lbl in (
                ("train/box_loss", "box_loss"),
                ("train/cls_loss", "cls_loss"),
                ("train/dfl_loss", "dfl_loss"),
                ("train/angle_loss", "angle_loss"),
            ):
                if key in yolo_data and len(yolo_data[key]) == len(ep):
                    ax.plot(ep, yolo_data[key], marker="o", markersize=3, label=lbl)
            ax.set_xlabel("Epoch")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No YOLO results.csv", ha="center", va="center", color="gray")
        ax.set_title("YOLO-OBB Training Losses")
        ax.grid(True, alpha=0.3)

        # Panel 2: YOLO Val Metrics + Final Test mAP@0.5 marker
        ax = axes[0, 1]
        if has_yolo:
            ep = yolo_data["epoch"]
            for key, lbl in (
                ("metrics/precision(B)", "Val P"),
                ("metrics/recall(B)", "Val R"),
                ("metrics/mAP50(B)", "Val mAP@0.5"),
                ("metrics/mAP50-95(B)", "Val mAP@50-95"),
            ):
                if key in yolo_data and len(yolo_data[key]) == len(ep):
                    ax.plot(ep, yolo_data[key], marker="o", markersize=3, label=lbl)
            if final_metrics and isinstance(final_metrics.get("det_map50"), (int, float)):
                ax.axhline(final_metrics["det_map50"], linestyle="--", linewidth=1.2, label=f"Test mAP@0.5={final_metrics['det_map50']:.3f}")
            ax.set_xlabel("Epoch")
            ax.set_ylim(-0.02, 1.05)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No YOLO validation metrics", ha="center", va="center", color="gray")
        ax.set_title("YOLO-OBB Validation Metrics & Locked Test")
        ax.grid(True, alpha=0.3)

        # Panel 3: PP-OCRv5_mobile_rec Loss
        ax = axes[1, 0]
        if has_rec:
            st = rec_data["train"]["step"]
            ax.plot(st, rec_data["train"]["loss"], label="total_loss", linewidth=1.6)
            if any(x == x for x in rec_data["train"]["ctc_loss"]):
                ax.plot(st, rec_data["train"]["ctc_loss"], linestyle="--", alpha=0.8, label="CTCLoss")
            if any(x == x for x in rec_data["train"]["nrtr_loss"]):
                ax.plot(st, rec_data["train"]["nrtr_loss"], linestyle=":", alpha=0.8, label="NRTRLoss")
            ax.set_xlabel("Global Step")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No PP-OCRv5_mobile_rec log steps", ha="center", va="center", color="gray")
        ax.set_title("PP-OCRv5_mobile_rec Training Loss")
        ax.grid(True, alpha=0.3)

        # Panel 4: PP-OCRv5_mobile_rec Train/Eval Acc & 1-NED + Final Test GT-Crop Acc
        ax = axes[1, 1]
        if has_rec:
            st = rec_data["train"]["step"]
            ax.plot(st, rec_data["train"]["acc"], label="Train Acc", linewidth=1.5)
            ax.plot(st, rec_data["train"]["norm_edit_dis"], label="Train 1-NED", alpha=0.8)
            ev = rec_data["eval"]
            if ev.get("step"):
                ax.plot(ev["step"], ev["acc"], marker="s", markersize=6, linewidth=1.5, label="Val Acc")
                ax.plot(ev["step"], ev["norm_edit_dis"], marker="^", markersize=6, linewidth=1.5, label="Val 1-NED")
            if final_metrics and isinstance(final_metrics.get("rec_gt_exact_acc"), (int, float)):
                ax.axhline(
                    final_metrics["rec_gt_exact_acc"],
                    linestyle="--",
                    linewidth=1.2,
                    label=f"Test GT-Crop Acc={final_metrics['rec_gt_exact_acc']:.3f}",
                )
            ax.set_xlabel("Global Step")
            ax.set_ylim(-0.02, 1.05)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No PP-OCRv5_mobile_rec metrics", ha="center", va="center", color="gray")
        ax.set_title("PP-OCRv5_mobile_rec Acc / 1-NED & Locked Test")
        ax.grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0.0, 1, 0.96])
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        return {"curves_png": png_path.as_posix(), "curves_json": json_path.as_posix(), "has_yolo": has_yolo, "has_rec": has_rec}
    except ImportError:
        return {"curves_png": "", "curves_json": json_path.as_posix(), "has_yolo": has_yolo, "has_rec": has_rec}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate training curves PNG + JSON for a run directory")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    rdir = Path(args.run_dir)
    metrics: dict[str, Any] = {}
    mf = rdir / "metrics.json"
    if mf.exists():
        metrics = json.loads(mf.read_text(encoding="utf-8")).get("overall", {})
    out = generate_training_curves(rdir, final_metrics=metrics)
    print(f"Curves generated: {out}")


if __name__ == "__main__":
    main()
