"""Background training + locked-test quantitative evaluation job runner for Admin Console."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common import get_code_version, load_yaml, save_json, sha256_file
from src.eval.evaluator import compute_metric_delta, run_evaluation
from src.eval.training_curves import generate_training_curves
from src.registry.model_registry import (
    DEFAULT_ACTIVE_META_PATH,
    DEFAULT_REGISTRY_PATH,
    evaluate_promotion_gate,
    get_version,
    load_registry,
    register_det_version,
    register_rec_version,
    register_version,
)

_LOCK = threading.Lock()
_ACTIVE_JOB: dict[str, Any] = {"run_id": None, "thread": None}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def _latest_job_status_path(runs_dir: Path) -> Path:
    return runs_dir / "latest_train_job.json"


def get_job_status(repo_root: Path, max_log_lines: int = 40) -> dict[str, Any]:
    runs_dir = repo_root / "runs"
    pointer = _latest_job_status_path(runs_dir)
    if not pointer.exists():
        return {"status": "idle", "message": "暂无训练任务记录。", "log_tail": "", "metrics": None, "delta": None}
    meta = json.loads(pointer.read_text(encoding="utf-8"))
    run_dir = Path(meta.get("run_dir", ""))
    status_file = run_dir / "status.json"
    if status_file.exists():
        st = json.loads(status_file.read_text(encoding="utf-8"))
    else:
        st = meta
    log_file = run_dir / "train.log"
    tail = ""
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-max_log_lines:])
    st["log_tail"] = tail
    return st


def _stream_subprocess(cmd: list[str], cwd: Path, log_path: Path) -> None:
    _append_log(log_path, f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with open(log_path, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Subprocess failed with exit code {code}: {' '.join(cmd[:4])}")


def _run_job_worker(
    repo_root: Path,
    run_id: str,
    run_dir: Path,
    dataset_version: str,
    mode: str,  # yolo_only | rec_only | joint
    yolo_base_weights: str,
    yolo_epochs: int,
    yolo_batch: int,
    rec_epochs: int,
    rec_batch: int,
    rec_pretrained: str,
    device: str,
    eval_manifest_override: str | None = None,
) -> None:
    status_file = run_dir / "status.json"
    log_file = run_dir / "train.log"
    cfg_path = repo_root / "configs" / "project.yaml"
    cfg = load_yaml(cfg_path)
    cfg_sha = sha256_file(cfg_path) if cfg_path.exists() else ""
    code_ver = get_code_version(repo_root)
    reg_path = repo_root / DEFAULT_REGISTRY_PATH
    active_meta_path = repo_root / DEFAULT_ACTIVE_META_PATH

    def _set_state(state: str, **extra: Any) -> None:
        payload = {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "dataset_version": dataset_version,
            "train_config_sha256": cfg_sha,
            "code_version": code_ver["version_tag"],
            "mode": mode,
            "device": device,
            "status": state,
            "updated_at": _utc_now(),
            **extra,
        }
        save_json(payload, status_file)
        save_json({"run_id": run_id, "run_dir": run_dir.as_posix(), "status": state}, _latest_job_status_path(repo_root / "runs"))

    try:
        _set_state("running", phase="init")
        vdir = repo_root / "data" / "versions" / dataset_version
        if not vdir.exists():
            raise FileNotFoundError(f"数据集版本不存在：{vdir}")

        eval_manifest = Path(eval_manifest_override) if eval_manifest_override else (vdir / "manifests" / "test.jsonl")
        if not eval_manifest.exists():
            raise FileNotFoundError(f"锁定测试集不存在：{eval_manifest}")

        # Resolve baseline (currently active model) for delta comparison
        reg = load_registry(reg_path)
        active_id = reg.get("active_version_id", "pretrained-v0")
        active_entry = get_version(active_id, reg_path) or {}
        baseline_metrics = active_entry.get("metrics", {}) or {}
        yolo_out_weights = active_entry.get("yolo_model_path", yolo_base_weights)
        rec_model_name = str(cfg["models"]["ppocr_rec"]["model_name"])
        rec_out_dir = active_entry.get("ppocr_rec_model_dir") or ""

        py_exe = sys.executable

        if mode in ("yolo_only", "joint"):
            _set_state("running", phase="training_yolo_obb")
            _append_log(log_file, f"=== Stage 1: Fine-tuning YOLO-OBB on {dataset_version} (epochs={yolo_epochs}, batch={yolo_batch}, device={device}) ===")
            dataset_yaml = vdir / "yolo_obb" / "dataset.yaml"
            yolo_dev = "0" if (device.startswith("cuda") or device == "0") else "cpu"
            cmd_yolo = [
                py_exe, "-m", "src.train.train_yolo_obb",
                "--dataset-yaml", str(dataset_yaml),
                "--run-dir", str(run_dir),
                "--weights", yolo_base_weights,
                "--epochs", str(yolo_epochs),
                "--batch", str(yolo_batch),
                "--device", yolo_dev,
            ]
            _stream_subprocess(cmd_yolo, repo_root, log_file)
            yolo_out_weights = (run_dir / "yolo_best.pt").as_posix()
            _append_log(log_file, f"YOLO-OBB done -> {yolo_out_weights}")

        if mode in ("rec_only", "joint"):
            _set_state("running", phase="training_ppocr_rec")
            _append_log(log_file, f"=== Stage 2: Fine-tuning PP-OCRv5_mobile_rec on {dataset_version} (epochs={rec_epochs}, batch={rec_batch}) ===")
            train_txt = vdir / "ppocr_rec" / "train_gt.txt"
            val_txt = vdir / "ppocr_rec" / "val_gt.txt"
            if not train_txt.exists() or not train_txt.read_text(encoding="utf-8").strip():
                raise RuntimeError("PP-OCR 识别训练集 train_gt.txt 为空（缺少带文本标注的裁剪图）。")
            cmd_rec = [
                py_exe, "-m", "src.train.train_ppocr_rec",
                "--train-label-txt", str(train_txt),
                "--run-dir", str(run_dir),
                "--epochs", str(rec_epochs),
                "--batch-size", str(rec_batch),
            ]
            if val_txt.exists() and val_txt.read_text(encoding="utf-8").strip():
                cmd_rec.extend(["--eval-label-txt", str(val_txt)])
            if rec_pretrained.strip():
                cmd_rec.extend(["--pretrained", rec_pretrained.strip()])
            if device == "cpu":
                cmd_rec.append("--cpu")
            _stream_subprocess(cmd_rec, repo_root, log_file)
            rec_out_dir = (run_dir / "ppocr_rec_infer").as_posix()
            _append_log(log_file, f"PP-OCRv5_mobile_rec done -> {rec_out_dir}")

        # Quantitative evaluation on locked test set
        _set_state("running", phase="evaluating")
        _append_log(log_file, f"=== Stage 3: Quantitative evaluation on {eval_manifest.name} (mAP@0.5, Rec Acc, Latency, Size, Slices) ===")
        metrics_path = run_dir / "metrics.json"
        metrics = run_evaluation(
            eval_manifest=eval_manifest,
            repo_root=repo_root,
            cfg=cfg,
            yolo_weights=yolo_out_weights,
            rec_model_name=rec_model_name,
            rec_model_dir=rec_out_dir or None,
            device=device,
            out_path=metrics_path,
            latency_warmup=3,
            latency_iters=20,
            run_decoupled_rec=True,
        )
        # Always compare baseline on the EXACT SAME locked eval_manifest (avoid apples-to-oranges cross-set deltas)
        eval_manifest_posix = eval_manifest.resolve().as_posix()
        baseline_eval_manifest = str(active_entry.get("eval_manifest", ""))
        need_baseline_reeval = (
            not baseline_metrics
            or baseline_metrics.get("images") != metrics["overall"].get("images")
            or (baseline_eval_manifest and baseline_eval_manifest != eval_manifest_posix)
        )
        baseline_by_domain: dict[str, Any] = {}
        if need_baseline_reeval and active_entry.get("yolo_model_path"):
            try:
                _append_log(log_file, f"=== Stage 3b: Re-evaluating baseline `{active_id}` on same {eval_manifest.name} for apples-to-apples delta ===")
                base_cache = repo_root / "runs" / "eval_cache" / f"{active_id}_{eval_manifest.parent.parent.name}_{eval_manifest.stem}.json"
                base_eval = run_evaluation(
                    eval_manifest=eval_manifest,
                    repo_root=repo_root,
                    cfg=cfg,
                    yolo_weights=active_entry["yolo_model_path"],
                    rec_model_name=active_entry.get("ppocr_rec_model_name", rec_model_name),
                    rec_model_dir=active_entry.get("ppocr_rec_model_dir") or None,
                    device=device,
                    out_path=base_cache,
                    latency_warmup=2,
                    latency_iters=10,
                    run_decoupled_rec=True,
                )
                baseline_metrics = base_eval["overall"]
                baseline_by_domain = base_eval.get("by_domain", {})
            except Exception as base_exc:
                _append_log(log_file, f"[warn] Baseline same-testset re-eval failed ({base_exc}); falling back to cached metrics.")

        delta = compute_metric_delta(metrics["overall"], baseline_metrics)
        delta_by_domain: dict[str, Any] = {}
        for dom, c_dom in metrics.get("by_domain", {}).items():
            b_dom = baseline_by_domain.get(dom)
            if isinstance(b_dom, dict):
                delta_by_domain[dom] = compute_metric_delta(c_dom, b_dom)
        same_ts = bool(baseline_metrics.get("images") == metrics["overall"].get("images"))
        gate = evaluate_promotion_gate(metrics["overall"], baseline_metrics, same_testset=same_ts)
        save_json(
            {
                "baseline_version": active_id,
                "eval_manifest": eval_manifest_posix,
                "same_testset": same_ts,
                "delta": delta,
                "promotion_gate": gate,
                "candidate_by_domain": metrics.get("by_domain", {}),
                "baseline_by_domain": baseline_by_domain,
                "delta_by_domain": delta_by_domain,
            },
            run_dir / "delta_vs_active.json",
        )

        # Persist per-epoch/step training curves PNG + JSON for retrospective review
        curves_info = generate_training_curves(
            run_dir=run_dir,
            final_metrics=metrics["overall"],
            baseline_metrics=baseline_metrics,
            baseline_version=active_id,
        )
        _append_log(log_file, f"CURVES SAVED: {curves_info}")

        # Auto-register independent det/rec components + combined E2E version
        round_num = int(dataset_version[1:]) if dataset_version.startswith("v") and dataset_version[1:].isdigit() else None
        det_ver_id = active_entry.get("det_version_id", "")
        rec_ver_id = active_entry.get("rec_version_id", "")
        if mode in ("yolo_only", "joint"):
            det_ver_id = f"det-{run_id}"
            register_det_version(
                {
                    "version_id": det_ver_id,
                    "display_name": f"YOLO-OBB ({dataset_version} / {run_id})",
                    "family": "evolution",
                    "round": round_num,
                    "backend": "ultralytics_pt",
                    "model_path": yolo_out_weights,
                    "notes": f"Trained on {dataset_version} ({mode})",
                },
                registry_path=reg_path,
            )
        if mode in ("rec_only", "joint"):
            rec_ver_id = f"rec-{run_id}"
            register_rec_version(
                {
                    "version_id": rec_ver_id,
                    "display_name": f"PP-OCRv5_mobile_rec ({dataset_version} / {run_id})",
                    "family": "evolution",
                    "round": round_num,
                    "backend": "paddle_infer",
                    "model_name": rec_model_name,
                    "model_dir": rec_out_dir,
                    "notes": f"Trained on {dataset_version} ({mode})",
                },
                registry_path=reg_path,
            )

        register_version(
            {
                "version_id": run_id,
                "display_name": f"{dataset_version} ({mode})",
                "family": "evolution",
                "round": round_num,
                "backend": "ultralytics_pt+paddle_infer",
                "det_version_id": det_ver_id,
                "rec_version_id": rec_ver_id,
                "yolo_model_path": yolo_out_weights,
                "ppocr_rec_model_name": rec_model_name,
                "ppocr_rec_model_dir": rec_out_dir,
                "size_mb": metrics["overall"].get("total_size_mb"),
                "metrics": metrics["overall"],
                "eval_manifest": eval_manifest_posix,
                "dataset_version": dataset_version,
                "train_config_sha256": cfg_sha,
                "code_version": code_ver["version_tag"],
                "notes": f"Trained on {dataset_version} ({mode}) | code={code_ver['version_tag']} | eval={eval_manifest.name} ({metrics['overall'].get('images')} imgs) | vs {active_id}",
            },
            registry_path=reg_path,
        )
        _append_log(log_file, f"DONE: metrics={json.dumps(metrics['overall'], ensure_ascii=False)}")
        _append_log(log_file, f"DELTA vs {active_id}: {json.dumps(delta, ensure_ascii=False)}")
        _append_log(log_file, f"PROMOTION GATE: {json.dumps(gate, ensure_ascii=False)}")
        _set_state(
            "succeeded",
            phase="completed",
            baseline_version=active_id,
            eval_manifest=eval_manifest_posix,
            same_testset=same_ts,
            promotion_gate=gate,
            metrics=metrics["overall"],
            by_domain=metrics.get("by_domain", {}),
            by_imaging_condition=metrics.get("by_imaging_condition", {}),
            delta=delta,
            delta_by_domain=delta_by_domain,
            curves_png=curves_info.get("curves_png", ""),
            curves_json=curves_info.get("curves_json", ""),
            registered_version_id=run_id,
            metrics_path=metrics_path.as_posix(),
        )
    except Exception as exc:
        tb = traceback.format_exc()
        _append_log(log_file, f"ERROR: {exc}\n{tb}")
        _set_state("failed", phase="error", error=str(exc))


def start_training_job(
    repo_root: Path,
    dataset_version: str,
    mode: str = "joint",
    yolo_base_weights: str = "yolo11n-obb.pt",
    yolo_epochs: int = 20,
    yolo_batch: int = 8,
    rec_epochs: int = 10,
    rec_batch: int = 32,
    rec_pretrained: str = "",
    device: str = "cuda:0",
    run_id: str | None = None,
    eval_manifest_override: str | None = None,
) -> dict[str, Any]:
    with _LOCK:
        th = _ACTIVE_JOB.get("thread")
        if th is not None and th.is_alive():
            raise RuntimeError(f"已有训练任务运行中：{_ACTIVE_JOB['run_id']}")

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        rid = (run_id or "").strip() or f"{dataset_version}-{mode}-{ts}"
        run_dir = repo_root / "runs" / "jobs" / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(
            {"run_id": rid, "run_dir": run_dir.as_posix(), "status": "running", "phase": "queued", "updated_at": _utc_now()},
            run_dir / "status.json",
        )
        save_json({"run_id": rid, "run_dir": run_dir.as_posix(), "status": "running"}, _latest_job_status_path(repo_root / "runs"))

        t = threading.Thread(
            target=_run_job_worker,
            kwargs={
                "repo_root": repo_root,
                "run_id": rid,
                "run_dir": run_dir,
                "dataset_version": dataset_version,
                "mode": mode,
                "yolo_base_weights": yolo_base_weights,
                "yolo_epochs": int(yolo_epochs),
                "yolo_batch": int(yolo_batch),
                "rec_epochs": int(rec_epochs),
                "rec_batch": int(rec_batch),
                "rec_pretrained": rec_pretrained,
                "device": device,
                "eval_manifest_override": eval_manifest_override,
            },
            daemon=True,
        )
        _ACTIVE_JOB["run_id"] = rid
        _ACTIVE_JOB["thread"] = t
        t.start()
        return {"run_id": rid, "run_dir": run_dir.as_posix(), "status": "running"}
