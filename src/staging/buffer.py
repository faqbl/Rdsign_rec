"""Thread-safe staging buffer lifecycle for Admin Console:

  Label Studio (completed annotations)
        │  pull_and_split_from_ls(test_ratio)
        ▼
  data/staging/buffer/
    ├── train.jsonl    # staged training pool (initial_self / online_reflow / merged public)
    ├── public.jsonl   # staged public data (merges into train before/at publish)
    └── test.jsonl     # staged incremental test pool
        │  merge_public_into_train()  [explicit or automatic at publish]
        │  publish_and_clear(version)
        ▼
  data/versions/<version>/   (immutable YOLO-OBB + PaddleOCR Det/Rec + report + SHA-256)
  + buffer cleared back to 0 / 0 / 0 for next round accumulation!
"""

from __future__ import annotations

import json
import random
import tempfile
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common import (
    ImageRecord,
    assert_no_leakage,
    read_jsonl,
    save_json,
    write_jsonl,
)
from src.exporters.version_snapshot import (
    SOURCE_CATEGORIES,
    infer_source_category,
    load_ls_export_as_records,
    publish_presplit_version,
)
from src.ingest.convert import deduplicate_records

_LOCK = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StagingBuffer:
    """Manages staged `train`, `public`, and `test` queues prior to version publishing."""

    def __init__(self, repo_root: str | Path, versions_root: str | Path | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.staging_dir = self.repo_root / "data" / "staging"
        self.buffer_dir = self.staging_dir / "buffer"
        self.versions_root = Path(versions_root).resolve() if versions_root else (self.repo_root / "data" / "versions")
        self.train_path = self.buffer_dir / "train.jsonl"
        self.public_path = self.buffer_dir / "public.jsonl"
        self.test_path = self.buffer_dir / "test.jsonl"
        self.state_path = self.buffer_dir / "state.json"
        self.buffer_dir.mkdir(parents=True, exist_ok=True)

    def _read_state_unlocked(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "initialized": False,
                "last_published_version": None,
                "last_published_at": None,
                "last_pull_at": None,
                "last_pull_summary": None,
            }
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _save_state_unlocked(self, state: dict[str, Any]) -> None:
        save_json(state, self.state_path)

    def _published_seen_keys(self) -> tuple[set[str], set[str]]:
        ids: set[str] = set()
        hashes: set[str] = set()
        reg_path = self.versions_root / "registry.json"
        if not reg_path.exists():
            return ids, hashes
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        latest = reg.get("latest_version")
        if not latest:
            return ids, hashes
        all_manifest = self.versions_root / str(latest) / "manifests" / "all.jsonl"
        if all_manifest.exists():
            for rec in read_jsonl(all_manifest):
                ids.add(rec.image_id)
                hashes.add(rec.sha256)
        return ids, hashes

    def get_latest_published_version(self) -> str | None:
        reg_path = self.versions_root / "registry.json"
        if not reg_path.exists():
            return None
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        return reg.get("latest_version")

    def suggest_next_version(self) -> str:
        latest = self.get_latest_published_version()
        if not latest:
            return "v0"
        if latest.startswith("v") and latest[1:].isdigit():
            return f"v{int(latest[1:]) + 1}"
        return f"{latest}_next"

    def seed_initial_if_needed(self) -> dict[str, int]:
        """Seed buffer with pre-staged `public_10` and `test_5` exactly once (never after publish reset)."""
        with _LOCK:
            state = self._read_state_unlocked()
            if state.get("initialized"):
                return {"public_seeded": 0, "test_seeded": 0}

            pub_candidates = [
                self.staging_dir / "public_300" / "public_300_manifest.jsonl",
                self.staging_dir / "public_10" / "public_10_manifest.jsonl",
            ]
            test_candidates = [
                self.staging_dir / "test_60" / "test_60_manifest.jsonl",
                self.staging_dir / "test_5" / "test_5_manifest.jsonl",
            ]
            pub_src = next((p for p in pub_candidates if p.exists()), None)
            test_src = next((p for p in test_candidates if p.exists()), None)
            pub_recs = read_jsonl(pub_src) if pub_src else []
            test_recs = read_jsonl(test_src) if test_src else []

            for r in pub_recs:
                r.meta["source_category"] = "public"
            for r in test_recs:
                r.meta["source_category"] = infer_source_category(r, "initial_self")

            if pub_recs and not self.public_path.exists():
                write_jsonl(pub_recs, self.public_path)
            elif not self.public_path.exists():
                write_jsonl([], self.public_path)

            if test_recs and not self.test_path.exists():
                write_jsonl(test_recs, self.test_path)
            elif not self.test_path.exists():
                write_jsonl([], self.test_path)

            if not self.train_path.exists():
                write_jsonl([], self.train_path)

            state["initialized"] = True
            self._save_state_unlocked(state)
            self._sync_legacy_status_unlocked(state)
            return {"public_seeded": len(pub_recs), "test_seeded": len(test_recs)}

    def _sync_legacy_status_unlocked(self, state: dict[str, Any]) -> None:
        tr = read_jsonl(self.train_path)
        pb = read_jsonl(self.public_path)
        te = read_jsonl(self.test_path)
        save_json(
            {
                "v0_published": self.get_latest_published_version() is not None,
                "latest_published_version": self.get_latest_published_version(),
                "external_datasets_root": "/home/r/Projects/scene_text_datasets",
                "buffer_counts": {
                    "train": len(tr),
                    "public": len(pb),
                    "test": len(te),
                },
                "updated_at": _utc_now(),
            },
            self.staging_dir / "staging_status.json",
        )

    def get_stats(self) -> dict[str, Any]:
        with _LOCK:
            tr = read_jsonl(self.train_path)
            pb = read_jsonl(self.public_path)
            te = read_jsonl(self.test_path)
            state = self._read_state_unlocked()
            tr_src = Counter(str(r.meta.get("source_category", "initial_self")) for r in tr)
            te_src = Counter(str(r.meta.get("source_category", "initial_self")) for r in te)
            latest_ver = self.get_latest_published_version()
            return {
                "train_count": len(tr),
                "public_count": len(pb),
                "test_count": len(te),
                "total_staged": len(tr) + len(pb) + len(te),
                "train_by_source": {c: int(tr_src.get(c, 0)) for c in SOURCE_CATEGORIES},
                "test_by_source": {c: int(te_src.get(c, 0)) for c in SOURCE_CATEGORIES},
                "latest_published_version": latest_ver,
                "suggested_next_version": self.suggest_next_version(),
                "last_pull_at": state.get("last_pull_at"),
                "last_pull_summary": state.get("last_pull_summary"),
                "last_published_at": state.get("last_published_at"),
            }

    def ingest_and_split_records(
        self,
        incoming_records: list[ImageRecord],
        test_ratio: float = 0.2,
        seed: int = 42,
        default_source_category: str = "initial_self",
    ) -> dict[str, Any]:
        """Deduplicate completed annotations against buffer + published versions, then split into train/test."""
        with _LOCK:
            cur_train = read_jsonl(self.train_path)
            cur_public = read_jsonl(self.public_path)
            cur_test = read_jsonl(self.test_path)
            pub_ids, pub_hashes = self._published_seen_keys()

            seen_ids = pub_ids | {r.image_id for r in cur_train + cur_public + cur_test}
            seen_hashes = pub_hashes | {r.sha256 for r in cur_train + cur_public + cur_test}

            dedup_in, dup_in_batch = deduplicate_records(incoming_records)
            fresh: list[ImageRecord] = []
            skipped_seen = 0
            for rec in dedup_in:
                if rec.image_id in seen_ids or rec.sha256 in seen_hashes:
                    skipped_seen += 1
                    continue
                rec.meta["source_category"] = infer_source_category(rec, default_source_category)
                fresh.append(rec)
                seen_ids.add(rec.image_id)
                seen_hashes.add(rec.sha256)

            # Stratified deterministic split by source_category
            rng = random.Random(seed)
            groups: dict[str, list[ImageRecord]] = defaultdict(list)
            for rec in fresh:
                groups[str(rec.meta.get("source_category", default_source_category))].append(rec)

            add_test: list[ImageRecord] = []
            add_train: list[ImageRecord] = []
            for key in sorted(groups.keys()):
                items = list(groups[key])
                rng.shuffle(items)
                t_cnt = int(round(len(items) * max(0.0, min(0.8, test_ratio))))
                if len(items) >= 2 and test_ratio > 0 and t_cnt == 0:
                    t_cnt = 1
                t_cnt = min(t_cnt, len(items) - 1) if len(items) >= 2 else 0
                add_test.extend(items[:t_cnt])
                add_train.extend(items[t_cnt:])

            new_train = cur_train + add_train
            new_test = cur_test + add_test
            assert_no_leakage(new_train + cur_public, new_test, context="staging_buffer_split")

            write_jsonl(new_train, self.train_path)
            write_jsonl(new_test, self.test_path)

            summary = {
                "pulled_total": len(incoming_records),
                "added_train": len(add_train),
                "added_test": len(add_test),
                "skipped_already_staged_or_published": skipped_seen,
                "dups_dropped_in_batch": dup_in_batch,
                "test_ratio": test_ratio,
            }
            state = self._read_state_unlocked()
            state["initialized"] = True
            state["last_pull_at"] = _utc_now()
            state["last_pull_summary"] = summary
            self._save_state_unlocked(state)
            self._sync_legacy_status_unlocked(state)
            return summary

    def pull_and_split_from_ls(
        self,
        ls_url: str,
        ls_api_key: str,
        project_title: str,
        test_ratio: float = 0.2,
        seed: int = 42,
        default_source_category: str = "initial_self",
        ignore_token: str = "###",
    ) -> dict[str, Any]:
        from src.ls_bridge.client import LabelStudioClient

        client = LabelStudioClient(ls_url, ls_api_key, timeout=20)
        stats = client.get_project_stats(title=project_title)
        if not stats.get("has_project"):
            raise RuntimeError("Label Studio has no project yet.")
        exported = client.export_annotations(int(stats["project_id"]))
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tmp:
            json.dump(exported, tmp, ensure_ascii=False)
            tmp_path = Path(tmp.name)
        try:
            recs = load_ls_export_as_records(
                tmp_path,
                repo_root=self.repo_root,
                default_source_category=default_source_category,
                ignore_token=ignore_token,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
        return self.ingest_and_split_records(recs, test_ratio=test_ratio, seed=seed, default_source_category=default_source_category)

    def merge_public_into_train(self) -> dict[str, int]:
        """Move all staged `public` records into the staged `train` pool (keeping source_category='public')."""
        with _LOCK:
            cur_train = read_jsonl(self.train_path)
            cur_public = read_jsonl(self.public_path)
            cur_test = read_jsonl(self.test_path)
            if not cur_public:
                return {"merged": 0, "train_count": len(cur_train), "public_count": 0}

            seen_hashes = {r.sha256 for r in cur_train + cur_test}
            seen_ids = {r.image_id for r in cur_train + cur_test}
            merged: list[ImageRecord] = []
            for r in cur_public:
                if r.image_id in seen_ids or r.sha256 in seen_hashes:
                    continue
                r.meta["source_category"] = "public"
                merged.append(r)
                seen_ids.add(r.image_id)
                seen_hashes.add(r.sha256)

            new_train = cur_train + merged
            assert_no_leakage(new_train, cur_test, context="merge_public_into_train")
            write_jsonl(new_train, self.train_path)
            write_jsonl([], self.public_path)

            state = self._read_state_unlocked()
            state["initialized"] = True
            self._save_state_unlocked(state)
            self._sync_legacy_status_unlocked(state)
            return {"merged": len(merged), "train_count": len(new_train), "public_count": 0}

    def publish_and_clear(
        self,
        cfg: dict[str, Any],
        version: str | None = None,
        val_ratio: float = 0.15,
        seed: int = 42,
        skip_crops: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Merge remaining `public` into `train`, publish immutable version snapshot, and clear buffer to 0/0/0."""
        with _LOCK:
            cur_train = read_jsonl(self.train_path)
            cur_public = read_jsonl(self.public_path)
            cur_test = read_jsonl(self.test_path)

            # Ensure any remaining public samples merge into training pool (preserving source_category='public')
            for r in cur_public:
                r.meta["source_category"] = "public"
            combined_train_pool = cur_train + cur_public

            if not combined_train_pool and not cur_test:
                raise RuntimeError("暂存区为空（train/public/test 均为 0），无需发布。")

            parent_ver = self.get_latest_published_version()
            target_ver = (version or "").strip() or self.suggest_next_version()

            manifest = publish_presplit_version(
                version=target_ver,
                train_pool_records=combined_train_pool,
                test_new_records=cur_test,
                repo_root=self.repo_root,
                cfg=cfg,
                parent_version=parent_ver,
                versions_root=self.versions_root,
                val_ratio=val_ratio,
                seed=seed,
                skip_crops=skip_crops,
                notes=notes,
            )

            # Clear staging buffer queues back to 0 / 0 / 0 for next round accumulation!
            write_jsonl([], self.train_path)
            write_jsonl([], self.public_path)
            write_jsonl([], self.test_path)

            state = self._read_state_unlocked()
            state["initialized"] = True
            state["last_published_version"] = target_ver
            state["last_published_at"] = _utc_now()
            state["last_pull_summary"] = None
            self._save_state_unlocked(state)
            self._sync_legacy_status_unlocked(state)
            return manifest
