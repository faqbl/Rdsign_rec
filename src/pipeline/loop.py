"""Closed-loop multi-round orchestrator for Scheme B (YOLO-OBB + PP-OCRv5 + Label Studio)."""

from __future__ import annotations

import argparse
import hashlib
import math
import random
from pathlib import Path
from typing import Any

from src.common import (
    ImageRecord,
    TextRegion,
    assert_no_leakage,
    ensure_frozen_integrity,
    load_yaml,
    read_jsonl,
    save_json,
    set_global_seed,
    write_jsonl,
)
from src.eval.evaluator import evaluate_predictions
from src.eval.report import generate_report
from src.exporters.export_datasets import export_round_bundle
from src.ls_bridge.converters import (
    compute_correction_effort,
    ls_results_to_regions,
    make_ls_task_payload,
    regions_to_ls_results,
    write_ls_import_json,
)
from src.sampler.active_learning import score_prediction, select_batch


class _DryRunSimulator:
    """Deterministic simulator ONLY for validating closed-loop plumbing without GPUs/weights.

    Strictly marks outputs as dry_run_simulated so they are never confused with real benchmarks.
    """

    def __init__(self, train_records: list[ImageRecord], seed: int = 42) -> None:
        self.train_count = len(train_records)
        self.domain_counts: dict[str, int] = {}
        for r in train_records:
            self.domain_counts[r.domain] = self.domain_counts.get(r.domain, 0) + 1
        self.seed = seed

    def _domain_skill(self, domain: str) -> float:
        dom_n = self.domain_counts.get(domain, 0)
        # Smooth saturating learning curve tied to total + domain-specific samples seen
        total_term = 1.0 - math.exp(-self.train_count / 45.0)
        dom_term = 1.0 - math.exp(-dom_n / 18.0)
        return max(0.25, min(0.96, 0.25 + 0.30 * total_term + 0.42 * dom_term))

    def predict_record(self, rec: ImageRecord) -> list[TextRegion]:
        h = int(hashlib.md5(f"{self.seed}:{self.train_count}:{rec.image_id}".encode()).hexdigest()[:8], 16)
        rng = random.Random(h)
        skill = self._domain_skill(rec.domain)
        preds: list[TextRegion] = []
        for idx, gt in enumerate(rec.regions):
            if gt.ignore:
                continue
            if rng.random() > skill:
                continue  # simulated miss
            jitter = max(0.5, (1.0 - skill) * 14.0)
            pts = [[x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)] for x, y in gt.points]
            if rng.random() < skill:
                text = gt.text
                rec_conf = min(0.99, max(0.45, skill + rng.uniform(-0.08, 0.08)))
            else:
                text = gt.text[:-1] + "?" if gt.text else "?"
                rec_conf = max(0.20, min(0.75, skill * 0.65 + rng.uniform(-0.1, 0.1)))
            det_conf = min(0.99, max(0.30, skill + rng.uniform(-0.12, 0.10)))
            preds.append(
                TextRegion(
                    id=f"sim_{idx:03d}",
                    points=pts,
                    text=text,
                    label=gt.label,
                    ignore=False,
                    det_score=round(det_conf, 4),
                    rec_score=round(rec_conf, 4),
                    source="pred",
                )
            )
        return preds


def _simulate_ls_review_roundtrip(
    rec: ImageRecord,
    pred_regions: list[TextRegion],
    model_version: str,
) -> tuple[list[TextRegion], dict[str, float]]:
    """Round-trip Label Studio JSON serialization and simulate GT acceptance."""
    task = make_ls_task_payload(rec, model_version=model_version, predicted_regions=pred_regions)
    raw_pred_results = task["predictions"][0]["result"] if task.get("predictions") else []
    parsed_preds = ls_results_to_regions(raw_pred_results, rec.width, rec.height, source="pred")

    # Simulate human editing to ground truth and serialize/deserialize once more
    gt_results = regions_to_ls_results(rec.regions, rec.width, rec.height)
    accepted = ls_results_to_regions(gt_results, rec.width, rec.height, source="gt_simulated")
    effort = compute_correction_effort(parsed_preds, accepted)
    return accepted, effort


def _update_active_model_meta(
    meta_path: Path,
    model_version: str,
    yolo_weights: str,
    rec_model_name: str,
    rec_model_dir: str | None,
) -> None:
    save_json(
        {
            "model_version": model_version,
            "yolo_model_path": yolo_weights,
            "ppocr_rec_model_name": rec_model_name,
            "ppocr_rec_model_dir": rec_model_dir or "",
        },
        meta_path,
    )


def run_experiment(
    cfg: dict[str, Any],
    al_cfg: dict[str, Any],
    strategy: str,
    mode: str,
    rounds: int,
    run_tag: str,
    skip_crops: bool = False,
    skip_rec_train: bool = False,
    yolo_epochs: int | None = None,
    device: str = "cpu",
    review_source: str = "gt_sim",
) -> list[dict[str, Any]]:
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    eval_frozen_path = repo_root / cfg["paths"]["eval_frozen"]
    eval_sha_path = repo_root / cfg["paths"]["eval_frozen_sha256"]
    frozen_sha = ensure_frozen_integrity(eval_frozen_path, eval_sha_path)
    eval_records = read_jsonl(eval_frozen_path)
    cold_start_pool = read_jsonl(repo_root / cfg["paths"]["cold_start_pool"])
    reflow_pool = read_jsonl(repo_root / cfg["paths"]["reflow_pool"])

    assert_no_leakage(cold_start_pool + reflow_pool, eval_records, context="loop_start")

    budgets = list(cfg["split"].get("round_budgets", [200, 250, 250]))
    while len(budgets) < rounds:
        budgets.append(budgets[-1])

    exp_dir = repo_root / cfg["paths"]["runs_dir"] / run_tag / strategy
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_json({"project": cfg, "active_learning": al_cfg, "strategy": strategy, "mode": mode, "rounds": rounds, "eval_frozen_sha256": frozen_sha}, exp_dir / "effective_config.json")

    labeled: list[ImageRecord] = list(cold_start_pool)
    unlabeled: list[ImageRecord] = list(reflow_pool)
    round_summaries: list[dict[str, Any]] = []

    current_yolo_weights = str(cfg["models"]["yolo"]["base_weights"])
    current_rec_dir: str | None = None
    rec_model_name = str(cfg["models"]["ppocr_rec"]["model_name"])
    active_meta_path = repo_root / cfg["paths"]["active_model_meta"]

    for r in range(0, rounds + 1):
        round_dir = exp_dir / f"round_{r}"
        round_dir.mkdir(parents=True, exist_ok=True)
        model_version = f"{run_tag}-{strategy}-r{r}"

        added_human = 0
        added_pseudo = 0
        avg_effort: dict[str, float] = {"mean_box_iou": 0.0, "box_change_rate": 0.0, "text_edit_rate": 0.0, "added_or_removed": 0.0}

        if r > 0 and unlabeled:
            budget = int(budgets[r - 1])
            if mode == "dry-run":
                sim_prev = _DryRunSimulator(labeled, seed=seed + r)
                scored = [
                    score_prediction(
                        rec,
                        sim_prev.predict_record(rec),
                        al_cfg,
                        image_abs_path=repo_root / rec.image_path,
                        round_idx=r,
                    )
                    for rec in unlabeled
                ]
            else:
                from src.pipeline.e2e import SceneTextE2EPipeline

                pipe = SceneTextE2EPipeline(
                    yolo_model_path=current_yolo_weights,
                    ppocr_rec_model_name=rec_model_name,
                    ppocr_rec_model_dir=current_rec_dir,
                    device=device,
                    yolo_conf=float(cfg["inference"]["yolo_conf"]),
                    yolo_iou=float(cfg["inference"]["yolo_iou"]),
                    yolo_imgsz=int(cfg["inference"]["yolo_imgsz"]),
                    rec_batch_size=int(cfg["inference"]["rec_batch_size"]),
                    crop_padding_ratio=float(cfg["inference"]["crop_padding_ratio"]),
                    auto_rotate_vertical=bool(cfg["inference"]["auto_rotate_vertical"]),
                    vertical_hw_ratio=float(cfg["inference"]["vertical_hw_ratio"]),
                    model_version=f"{run_tag}-{strategy}-r{r - 1}",
                )
                scored = []
                for rec in unlabeled:
                    pred = pipe.predict_image(repo_root / rec.image_path)
                    scored.append(
                        score_prediction(
                            rec,
                            pred.regions,
                            al_cfg,
                            image_abs_path=repo_root / rec.image_path,
                            round_idx=r,
                        )
                    )

            human_batch, pseudo_batch = select_batch(
                candidates=scored,
                budget=budget,
                strategy=strategy,
                al_cfg=al_cfg,
                seed=seed + r * 17,
                repo_root=repo_root,
            )

            # Always emit Label Studio import JSON so humans can inspect/review the exact batch
            ls_tasks = [
                make_ls_task_payload(
                    c.record,
                    model_version=f"{run_tag}-{strategy}-r{r - 1}",
                    predicted_regions=c.pred_regions,
                    prediction_score=1.0 - c.uncertainty,
                    uncertainty_score=c.uncertainty,
                    review_bucket="human_review",
                )
                for c in human_batch
            ] + [
                make_ls_task_payload(
                    c.record,
                    model_version=f"{run_tag}-{strategy}-r{r - 1}",
                    predicted_regions=c.pred_regions,
                    prediction_score=1.0 - c.uncertainty,
                    uncertainty_score=c.uncertainty,
                    review_bucket="pseudo_spot_check",
                )
                for c in pseudo_batch
            ]
            write_ls_import_json(ls_tasks, round_dir / "ls_import.json")

            efforts: list[dict[str, float]] = []
            selected_ids: set[str] = set()

            if review_source == "ls" and mode == "real":
                # In live LS review mode, save pending batch and stop cleanly until pulled
                pending_path = round_dir / "pending_source_manifest.jsonl"
                write_jsonl([c.record for c in human_batch + pseudo_batch], pending_path)
                print(
                    f"[Round {r}] Label Studio import JSON ready at {round_dir / 'ls_import.json'}. "
                    f"Push & review in Label Studio, then pull into {round_dir / 'reviewed.jsonl'} before training."
                )
                break

            for cand in human_batch:
                accepted_regs, eff = _simulate_ls_review_roundtrip(cand.record, cand.pred_regions, f"{run_tag}-{strategy}-r{r - 1}")
                efforts.append(eff)
                labeled.append(
                    ImageRecord(
                        image_id=cand.record.image_id,
                        image_path=cand.record.image_path,
                        width=cand.record.width,
                        height=cand.record.height,
                        sha256=cand.record.sha256,
                        domain=cand.record.domain,
                        original_split=cand.record.original_split,
                        regions=accepted_regs,
                        meta={**cand.record.meta, "annotation_source": "gt_simulated", "round_added": r},
                    )
                )
                selected_ids.add(cand.record.image_id)
                added_human += 1

            for cand in pseudo_batch:
                labeled.append(
                    ImageRecord(
                        image_id=cand.record.image_id,
                        image_path=cand.record.image_path,
                        width=cand.record.width,
                        height=cand.record.height,
                        sha256=cand.record.sha256,
                        domain=cand.record.domain,
                        original_split=cand.record.original_split,
                        regions=cand.pred_regions,
                        meta={**cand.record.meta, "annotation_source": "pseudo_auto", "round_added": r},
                    )
                )
                selected_ids.add(cand.record.image_id)
                added_pseudo += 1

            if efforts:
                for k in avg_effort:
                    avg_effort[k] = round(sum(e[k] for e in efforts) / len(efforts), 4)

            unlabeled = [rec for rec in unlabeled if rec.image_id not in selected_ids]

        # Save cumulative versioned manifest & export training bundle (strict leakage check!)
        train_manifest = round_dir / "train_manifest.jsonl"
        write_jsonl(labeled, train_manifest)
        export_dir = repo_root / cfg["paths"]["exports_dir"] / run_tag / strategy / f"v{r}"
        export_meta = export_round_bundle(
            train_manifest_path=train_manifest,
            eval_frozen_path=eval_frozen_path,
            eval_sha_path=eval_sha_path,
            repo_root=repo_root,
            export_dir=export_dir,
            crops_dir=repo_root / cfg["paths"]["crops_dir"],
            cfg=cfg,
            skip_crops=skip_crops or (mode == "dry-run"),
        )

        # Train (real) or simulate (dry-run), then evaluate strictly on frozen eval set
        if mode == "dry-run":
            sim_curr = _DryRunSimulator(labeled, seed=seed + r + 100)
            preds_by_id = {rec.image_id: sim_curr.predict_record(rec) for rec in eval_records}
            annotation_source = "dry_run_simulated"
        else:
            from src.pipeline.e2e import SceneTextE2EPipeline
            from src.train.train_yolo_obb import train_yolo_obb

            ycfg = cfg["models"]["yolo"]
            best_pt = train_yolo_obb(
                dataset_yaml=export_dir / "yolo_obb" / "dataset.yaml",
                run_dir=round_dir,
                base_weights=current_yolo_weights,
                imgsz=int(ycfg["imgsz"]),
                epochs=int(yolo_epochs if yolo_epochs is not None else ycfg["epochs"]),
                batch=int(ycfg["batch"]),
                lr0=float(ycfg["lr0"]),
                workers=int(ycfg["workers"]),
                device=device,
                patience=int(ycfg["patience"]),
                amp=bool(ycfg.get("amp", True)),
                seed=seed + r,
            )
            current_yolo_weights = str(best_pt)

            rcfg = cfg["models"]["ppocr_rec"]
            rec_repo = repo_root / rcfg["paddleocr_repo_dir"]
            if not skip_rec_train and not skip_crops and (rec_repo / "tools" / "train.py").exists():
                from src.train.train_ppocr_rec import run_ppocr_rec_training

                current_rec_dir = str(
                    run_ppocr_rec_training(
                        paddleocr_repo_dir=rec_repo,
                        config_template=repo_root / rcfg["config_template"],
                        crops_dir=repo_root / cfg["paths"]["crops_dir"],
                        train_label_txt=export_dir / "ppocr_rec" / "train_gt.txt",
                        eval_label_txt=None,
                        run_dir=round_dir,
                        epochs=int(rcfg["epochs"]),
                        batch_size=int(rcfg["batch_size"]),
                        use_gpu=device != "cpu",
                        pretrained_model=str(rcfg.get("pretrained_model", "")),
                        character_dict_path=str(rcfg.get("character_dict_path", "")),
                        max_text_length=int(rcfg.get("max_text_length", 40)),
                    )
                )

            _update_active_model_meta(active_meta_path, model_version, current_yolo_weights, rec_model_name, current_rec_dir)

            eval_pipe = SceneTextE2EPipeline(
                yolo_model_path=current_yolo_weights,
                ppocr_rec_model_name=rec_model_name,
                ppocr_rec_model_dir=current_rec_dir,
                device=device,
                yolo_conf=float(cfg["inference"]["yolo_conf"]),
                yolo_iou=float(cfg["inference"]["yolo_iou"]),
                yolo_imgsz=int(cfg["inference"]["yolo_imgsz"]),
                rec_batch_size=int(cfg["inference"]["rec_batch_size"]),
                crop_padding_ratio=float(cfg["inference"]["crop_padding_ratio"]),
                auto_rotate_vertical=bool(cfg["inference"]["auto_rotate_vertical"]),
                vertical_hw_ratio=float(cfg["inference"]["vertical_hw_ratio"]),
                model_version=model_version,
            )
            preds_by_id = {rec.image_id: eval_pipe.predict_image(repo_root / rec.image_path).regions for rec in eval_records}
            annotation_source = review_source if r > 0 else "cold_start"

        ecfg = cfg["eval"]
        metrics = evaluate_predictions(
            gt_records=eval_records,
            preds_by_id=preds_by_id,
            iou_threshold=float(ecfg["iou_threshold"]),
            case_sensitive=bool(ecfg["case_sensitive"]),
            strip_whitespace=bool(ecfg["strip_whitespace"]),
            normalize_fullwidth=bool(ecfg["normalize_fullwidth"]),
        )
        metrics["eval_frozen_sha256"] = frozen_sha
        save_json(metrics, round_dir / "metrics.json")

        row = {
            "run_tag": run_tag,
            "mode": mode,
            "strategy": strategy,
            "round": r,
            "train_images": len(labeled),
            "remaining_unlabeled": len(unlabeled),
            "added_human": added_human,
            "added_pseudo": added_pseudo,
            "annotation_source": annotation_source,
            "effort": avg_effort,
            "domain_counts": export_meta["domain_counts"],
            "overall": metrics["overall"],
            "by_domain": metrics["by_domain"],
            "by_label": metrics["by_label"],
        }
        save_json(row, round_dir / "round_summary.json")
        round_summaries.append(row)
        print(
            f"[{strategy} R{r} | {mode}] train={len(labeled)} (+{added_human}h/{added_pseudo}p) "
            f"det_hmean={metrics['overall']['det_hmean']:.4f} "
            f"rec_acc={metrics['overall']['rec_exact_acc']:.4f} "
            f"e2e_f1={metrics['overall']['e2e_f1']:.4f} "
            f"e2e_1_ned={metrics['overall']['e2e_1_minus_ned']:.4f}"
        )

    save_json(round_summaries, exp_dir / "history.json")
    return round_summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-round closed-loop evolution experiment")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--al-config", default="configs/active_learning.yaml")
    parser.add_argument("--mode", choices=["dry-run", "real"], default="dry-run")
    parser.add_argument("--strategies", nargs="+", default=["active", "random"], choices=["active", "random"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--run-tag", default="exp_scheme_b")
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--skip-rec-train", action="store_true")
    parser.add_argument("--yolo-epochs", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--review-source", choices=["gt_sim", "ls"], default="gt_sim")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    al_cfg = load_yaml(args.al_config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()

    all_rows: list[dict[str, Any]] = []
    for strat in args.strategies:
        rows = run_experiment(
            cfg=cfg,
            al_cfg=al_cfg,
            strategy=strat,
            mode=args.mode,
            rounds=args.rounds,
            run_tag=args.run_tag,
            skip_crops=args.skip_crops,
            skip_rec_train=args.skip_rec_train,
            yolo_epochs=args.yolo_epochs,
            device=args.device,
            review_source=args.review_source,
        )
        all_rows.extend(rows)

    reports_dir = repo_root / cfg["paths"]["reports_dir"]
    generate_report(all_rows, reports_dir, title=f"Scheme B Evolution Report ({args.run_tag} / {args.mode})")


if __name__ == "__main__":
    main()
