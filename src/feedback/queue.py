"""Persistent feedback queue connecting the Gradio frontend to Label Studio.

Supports:
  - Raw image + prediction snapshot archival (`images/` + `ls_tasks/*.json`)
  - SHA-256 duplicate detection & merge for anomaly (`incorrect`) re-labeling entries
  - Priority scoring (`P0` / `P1` / `P2` + numeric `priority_score`)
  - Lightweight PII desensitization on free-text feedback fields
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common import TextRegion, get_image_size, sha256_file
from src.feedback.desensitize import redact_text
from src.ls_bridge.converters import regions_to_ls_results

_LOCK = threading.Lock()

ERROR_TYPE_OPTIONS = [
    ("漏检 (missed_box)", "missed_box"),
    ("误检 (false_positive)", "false_positive"),
    ("框位置不准 (box_shift)", "box_shift"),
    ("文字识别错误 (text_error)", "text_error"),
    ("方向/弯曲分类错 (geom_error)", "geom_error"),
]

_ERROR_SEVERITY_WEIGHTS: dict[str, float] = {
    "missed_box": 2.0,
    "text_error": 1.8,
    "geom_error": 1.5,
    "box_shift": 1.2,
    "false_positive": 1.0,
}


def compute_feedback_priority(
    verdict: str,
    error_types: list[str] | None,
    regions: list[TextRegion] | None,
    report_count: int = 1,
) -> tuple[str, float]:
    """Return `(priority_tier, priority_score)` for scheduling anomaly re-labeling."""
    if verdict != "incorrect":
        return "NONE", 0.0

    errs = list(error_types or [])
    err_score = sum(_ERROR_SEVERITY_WEIGHTS.get(e, 1.0) for e in set(errs))
    # Lower model confidence means higher uncertainty / higher review priority
    low_conf_bonus = 0.0
    active_regs = [r for r in (regions or []) if not r.ignore]
    if not active_regs:
        low_conf_bonus = 1.5  # zero-box anomaly on user-flagged error image
    else:
        min_det = min((r.det_score if r.det_score is not None else 0.5) for r in active_regs)
        min_rec = min((r.rec_score if r.rec_score is not None else 0.5) for r in active_regs)
        low_conf_bonus = (1.0 - min_det) * 1.0 + (1.0 - min_rec) * 1.0

    repeat_bonus = max(0, report_count - 1) * 1.5
    score = round(err_score + low_conf_bonus + repeat_bonus, 3)

    if report_count >= 2 or score >= 5.0:
        tier = "P0"
    elif score >= 2.5 or ("missed_box" in errs) or ("text_error" in errs):
        tier = "P1"
    else:
        tier = "P2"
    return tier, score


class FeedbackQueue:
    """Thread-safe local feedback queue with dedup, priority, PII masking, and LS sync."""

    def __init__(self, root_dir: str | Path = "data/feedback_queue") -> None:
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / "images"
        self.ls_tasks_dir = self.root_dir / "ls_tasks"
        self.queue_file = self.root_dir / "queue.jsonl"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.ls_tasks_dir.mkdir(parents=True, exist_ok=True)

    def _read_all_unlocked(self) -> list[dict[str, Any]]:
        if not self.queue_file.exists():
            return []
        items: list[dict[str, Any]] = []
        with open(self.queue_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    def _write_all_unlocked(self, items: list[dict[str, Any]]) -> None:
        with open(self.queue_file, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def list_items(self) -> list[dict[str, Any]]:
        with _LOCK:
            return self._read_all_unlocked()

    def list_pending_prioritized(self) -> list[dict[str, Any]]:
        """Return pending_review/sync_failed items ordered by priority_score descending."""
        items = [x for x in self.list_items() if x.get("ls_status") in ("pending_review", "sync_failed")]
        tier_rank = {"P0": 0, "P1": 1, "P2": 2, "NONE": 3}
        items.sort(
            key=lambda x: (
                tier_rank.get(str(x.get("priority", "P2")), 2),
                -float(x.get("priority_score", 0.0)),
                str(x.get("created_at", "")),
            )
        )
        return items

    def get_stats(self) -> dict[str, Any]:
        items = self.list_items()
        verdicts = Counter(str(x.get("verdict", "unknown")) for x in items)
        statuses = Counter(str(x.get("ls_status", "pending_review")) for x in items)
        priorities = Counter(str(x.get("priority", "P2")) for x in items if x.get("verdict") == "incorrect")
        err_counts: Counter[str] = Counter()
        dup_merges = 0
        for x in items:
            for et in x.get("error_types", []):
                err_counts[str(et)] += 1
            rc = int(x.get("report_count", 1))
            if rc > 1:
                dup_merges += rc - 1
        pending = statuses.get("pending_review", 0) + statuses.get("sync_failed", 0)
        recent = list(reversed(items[-10:]))
        return {
            "total": len(items),
            "pending_count": pending,
            "synced_count": statuses.get("synced_to_ls", 0),
            "correct_count": verdicts.get("correct", 0),
            "incorrect_count": verdicts.get("incorrect", 0),
            "duplicate_merges": dup_merges,
            "priority_counts": dict(priorities),
            "error_type_counts": dict(err_counts),
            "recent": recent,
        }

    def enqueue(
        self,
        image_path: str | Path,
        model_version: str,
        verdict: str,
        error_types: list[str] | None = None,
        corrected_text: str = "",
        note: str = "",
        regions: list[TextRegion] | None = None,
        push_to_ls: bool = True,
        ls_url: str | None = None,
        ls_api_key: str | None = None,
        deduplicate: bool = True,
        apply_desensitize: bool = True,
    ) -> dict[str, Any]:
        src = Path(image_path)
        if not src.exists():
            raise FileNotFoundError(f"Feedback image does not exist: {src}")

        regs = list(regions or [])
        norm_verdict = "correct" if verdict in ("correct", "正确") else "incorrect"
        norm_errs = list(dict.fromkeys(str(e) for e in (error_types or [])))
        digest = sha256_file(src)

        pii_hits: dict[str, int] = {}
        clean_corr = corrected_text.strip()
        clean_note = note.strip()
        if apply_desensitize:
            clean_corr, h1 = redact_text(clean_corr)
            clean_note, h2 = redact_text(clean_note)
            for k, v in {**h1, **h2}.items():
                pii_hits[k] = h1.get(k, 0) + h2.get(k, 0)

        # Deduplicate repeated anomaly reports sharing identical image SHA-256
        if deduplicate and norm_verdict == "incorrect":
            with _LOCK:
                items = self._read_all_unlocked()
                existing = next(
                    (it for it in reversed(items) if it.get("verdict") == "incorrect" and it.get("sha256") == digest),
                    None,
                )
                if existing is not None:
                    merged_errs = list(dict.fromkeys(list(existing.get("error_types", [])) + norm_errs))
                    new_count = int(existing.get("report_count", 1)) + 1
                    tier, score = compute_feedback_priority("incorrect", merged_errs, regs, report_count=new_count)
                    existing["report_count"] = new_count
                    existing["error_types"] = merged_errs
                    existing["priority"] = tier
                    existing["priority_score"] = max(float(existing.get("priority_score", 0.0)), score)
                    existing["last_reported_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if clean_corr and clean_corr not in str(existing.get("corrected_text", "")):
                        existing["corrected_text"] = (str(existing.get("corrected_text", "")).strip() + "; " + clean_corr).strip("; ")
                    if clean_note and clean_note not in str(existing.get("note", "")):
                        existing["note"] = (str(existing.get("note", "")).strip() + " | " + clean_note).strip(" | ")
                    self._write_all_unlocked(items)
                    out = dict(existing)
                    out["deduplicated"] = True
                    return out

        fid = f"fb_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        ext = src.suffix.lower() or ".jpg"
        dst_img = self.images_dir / f"{fid}{ext}"
        shutil.copy2(src, dst_img)
        try:
            os.chmod(dst_img, 0o644)
        except OSError:
            pass
        width, height = get_image_size(dst_img)

        tier, score = compute_feedback_priority(norm_verdict, norm_errs, regs, report_count=1)
        ls_status = "not_required" if norm_verdict == "correct" else "pending_review"
        ls_task_path = ""
        ls_task_id = None
        ls_error = ""

        # Always emit Label Studio-compatible task JSON for incorrect/flagged images
        if norm_verdict == "incorrect":
            ls_rel = f"feedback_queue/images/{dst_img.name}"
            task_payload: dict[str, Any] = {
                "data": {
                    "image": f"/data/local-files/?d={ls_rel}",
                    "image_id": fid,
                    "domain": "user_feedback",
                    "source_category": "online_reflow",
                    "sha256": digest,
                    "review_bucket": "user_feedback_anomaly",
                    "verdict": norm_verdict,
                    "priority": tier,
                    "priority_score": score,
                    "report_count": 1,
                    "error_types": norm_errs,
                    "corrected_text": clean_corr,
                    "user_note": clean_note,
                }
            }
            if regs:
                task_payload["predictions"] = [
                    {
                        "model_version": model_version,
                        "score": round(
                            sum((r.det_score or 0.5) * (r.rec_score or 0.5) for r in regs) / len(regs),
                            4,
                        ),
                        "result": regions_to_ls_results(regs, width, height),
                    }
                ]
            tpath = self.ls_tasks_dir / f"{fid}.json"
            tpath.write_text(json.dumps(task_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            ls_task_path = tpath.as_posix()

            # Best-effort live push when Label Studio credentials are configured
            url = ls_url or os.getenv("LABEL_STUDIO_URL", "")
            api_key = ls_api_key or os.getenv("LABEL_STUDIO_API_KEY", "")
            if push_to_ls and url and api_key:
                try:
                    prev_np = os.environ.get("NO_PROXY", "")
                    if "127.0.0.1" not in prev_np:
                        os.environ["NO_PROXY"] = (prev_np + ",127.0.0.1,localhost").strip(",")
                    from src.ls_bridge.client import LabelStudioClient

                    xml_path = Path("labelstudio/labeling_config.xml")
                    xml = xml_path.read_text(encoding="utf-8") if xml_path.exists() else "<View><Image name='image' value='$image'/></View>"
                    client = LabelStudioClient(url, api_key, timeout=10)
                    project_id = client.ensure_project(os.getenv("LABEL_STUDIO_PROJECT_TITLE", "SceneText-Flywheel-SchemeB"), xml)
                    client.ensure_local_storage(
                        project_id,
                        path=str(self.images_dir.resolve()),
                        title="UserFeedbackImages",
                    )
                    res = client.import_tasks(project_id, [task_payload])
                    ls_status = "synced_to_ls"
                    ls_task_id = res.get("task_ids", [None])[0] if isinstance(res, dict) else None
                except Exception as exc:
                    ls_status = "sync_failed"
                    ls_error = str(exc)

        entry = {
            "feedback_id": fid,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "image_path": dst_img.as_posix(),
            "width": width,
            "height": height,
            "sha256": digest,
            "model_version": model_version,
            "verdict": norm_verdict,
            "error_types": norm_errs,
            "corrected_text": clean_corr,
            "note": clean_note,
            "num_regions": len(regs),
            "priority": tier,
            "priority_score": score,
            "report_count": 1,
            "deduplicated": False,
            "desensitization": {"applied": apply_desensitize, "hit_counts": pii_hits},
            "ls_status": ls_status,
            "ls_task_path": ls_task_path,
            "ls_task_id": ls_task_id,
            "ls_error": ls_error,
        }
        with _LOCK:
            with open(self.queue_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def sync_pending_to_ls(
        self,
        ls_url: str | None = None,
        ls_api_key: str | None = None,
        project_title: str | None = None,
    ) -> dict[str, Any]:
        """Push all pending_review / sync_failed feedback items to Label Studio in priority order."""
        url = (ls_url or os.getenv("LABEL_STUDIO_URL", "")).strip()
        api_key = (ls_api_key or os.getenv("LABEL_STUDIO_API_KEY", "")).strip()
        title = (project_title or os.getenv("LABEL_STUDIO_PROJECT_TITLE", "SceneText-Flywheel-SchemeB")).strip()
        if not url or not api_key:
            raise RuntimeError("Missing LABEL_STUDIO_URL or LABEL_STUDIO_API_KEY.")

        prev_np = os.environ.get("NO_PROXY", "")
        if "127.0.0.1" not in prev_np:
            os.environ["NO_PROXY"] = (prev_np + ",127.0.0.1,localhost").strip(",")

        from src.ls_bridge.client import LabelStudioClient

        xml_path = Path("labelstudio/labeling_config.xml")
        xml = xml_path.read_text(encoding="utf-8") if xml_path.exists() else "<View><Image name='image' value='$image'/></View>"
        client = LabelStudioClient(url, api_key, timeout=15)
        project_id = client.ensure_project(title, xml)
        client.ensure_local_storage(
            project_id,
            path=str(self.images_dir.resolve()),
            title="UserFeedbackImages",
        )

        synced = 0
        failed = 0
        errors: list[str] = []
        tier_rank = {"P0": 0, "P1": 1, "P2": 2, "NONE": 3}
        with _LOCK:
            items = self._read_all_unlocked()
            pending_indices = [
                i for i, item in enumerate(items)
                if item.get("ls_status") in ("pending_review", "sync_failed")
            ]
            pending_indices.sort(
                key=lambda i: (
                    tier_rank.get(str(items[i].get("priority", "P2")), 2),
                    -float(items[i].get("priority_score", 0.0)),
                )
            )
            for idx in pending_indices:
                item = items[idx]
                tpath = Path(str(item.get("ls_task_path", "")))
                if not tpath.exists():
                    item["ls_status"] = "sync_failed"
                    item["ls_error"] = f"Task JSON missing: {tpath}"
                    failed += 1
                    errors.append(item["ls_error"])
                    continue
                try:
                    task_payload = json.loads(tpath.read_text(encoding="utf-8"))
                    # Refresh merged priority metadata before syncing
                    task_payload.setdefault("data", {})
                    task_payload["data"]["priority"] = item.get("priority", "P2")
                    task_payload["data"]["priority_score"] = item.get("priority_score", 0.0)
                    task_payload["data"]["report_count"] = item.get("report_count", 1)
                    res = client.import_tasks(project_id, [task_payload])
                    item["ls_status"] = "synced_to_ls"
                    item["ls_task_id"] = res.get("task_ids", [None])[0] if isinstance(res, dict) else None
                    item["ls_error"] = ""
                    synced += 1
                except Exception as exc:
                    item["ls_status"] = "sync_failed"
                    item["ls_error"] = str(exc)
                    failed += 1
                    errors.append(f"{item.get('feedback_id')}: {exc}")

            self._write_all_unlocked(items)

        return {"project_id": project_id, "synced": synced, "failed": failed, "errors": errors}
