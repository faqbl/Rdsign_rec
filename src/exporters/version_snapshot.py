"""Dataset version snapshot publisher for Label Studio annotation assets.

Turns each completed Label Studio annotation round into an immutable, reusable,
leakage-free dataset version snapshot under `data/versions/<version>/`:
  - Trainable YOLO-OBB export (`images/{train,val,test}`, `labels/{train,val,test}`, `dataset.yaml`)
  - Trainable PaddleOCR Det (`ppocr_det/{train,val,test}_gt.txt`) & Rec (`ppocr_rec/{train,val,test}_gt.txt`)
  - Exact source provenance composition (`initial_self`, `public`, `online_reflow`)
  - Append-only, monotonically growing `test.jsonl` (strictly disjoint from `train`/`val`)
  - Machine-readable `snapshot_manifest.json`, `sha256sums.txt`, `SNAPSHOT_REPORT.md`, and `registry.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.common import (
    ImageRecord,
    assert_no_leakage,
    get_code_version,
    load_yaml,
    read_jsonl,
    save_json,
    sha256_file,
    write_jsonl,
)
from src.exporters.export_datasets import export_ppocr_rec, export_yolo_obb
from src.feedback.desensitize import audit_records_pii
from src.ingest.convert import deduplicate_records

SOURCE_CATEGORIES = ("initial_self", "public", "online_reflow")
SOURCE_LABELS_ZH = {
    "initial_self": "初始自采",
    "public": "公开数据",
    "online_reflow": "线上回流",
}

_PUBLIC_DOMAINS = {
    "total_text",
    "ctw1500",
    "rctw17",
    "icdar2015",
    "icdar",
    "art",
    "rects",
    "lsvt",
    "textocr",
    "cocotext",
    "public",
}
_ONLINE_DOMAINS = {
    "user_feedback",
    "online_reflow",
    "feedback_queue",
    "feedback",
    "online",
}
_SELF_DOMAINS = {
    "initial_self",
    "self_collected",
    "self",
    "custom_self",
    "synthetic_clean",
    "synthetic_hard",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def infer_source_category(rec: ImageRecord, default_source: str = "public") -> str:
    """Resolve canonical provenance bucket: initial_self | public | online_reflow."""
    explicit = str(rec.meta.get("source_category", "")).strip()
    if explicit in SOURCE_CATEGORIES:
        return explicit

    bucket = str(rec.meta.get("review_bucket", "")).strip().lower()
    ann_src = str(rec.meta.get("annotation_source", "")).strip().lower()
    dom = rec.domain.strip().lower()

    if dom in _ONLINE_DOMAINS or "feedback" in bucket or "reflow" in bucket or "online" in ann_src:
        return "online_reflow"
    if dom in _SELF_DOMAINS or "self" in bucket:
        return "initial_self"
    if dom in _PUBLIC_DOMAINS or any(dom.startswith(p) for p in ("icdar", "rctw", "ctw", "total_text", "rects", "lsvt", "art")):
        return "public"
    return default_source if default_source in SOURCE_CATEGORIES else "public"


def compute_source_breakdown(records: Sequence[ImageRecord]) -> dict[str, Any]:
    """Return exact counts and percentage ratios for initial_self / public / online_reflow."""
    total = len(records)
    counts = Counter(str(r.meta.get("source_category", "public")) for r in records)
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in SOURCE_CATEGORIES:
        c = int(counts.get(cat, 0))
        pct = round((c / total) * 100.0, 2) if total > 0 else 0.0
        by_cat[cat] = {"label_zh": SOURCE_LABELS_ZH[cat], "count": c, "ratio_pct": pct}
    return {"total": total, "categories": by_cat}


def compute_region_stats(records: Sequence[ImageRecord]) -> dict[str, Any]:
    label_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    valid_boxes = 0
    ignore_boxes = 0
    for rec in records:
        domain_counts[rec.domain] += 1
        for reg in rec.regions:
            label_counts[reg.label] += 1
            if reg.ignore:
                ignore_boxes += 1
            else:
                valid_boxes += 1
    return {
        "valid_boxes": valid_boxes,
        "ignore_boxes": ignore_boxes,
        "total_boxes": valid_boxes + ignore_boxes,
        "labels": dict(sorted(label_counts.items())),
        "domains": dict(sorted(domain_counts.items())),
    }


def _assert_pairwise_disjoint(
    train_recs: Sequence[ImageRecord],
    val_recs: Sequence[ImageRecord],
    test_recs: Sequence[ImageRecord],
    version: str,
) -> None:
    assert_no_leakage(train_recs, test_recs, context=f"{version}:train_vs_test")
    assert_no_leakage(val_recs, test_recs, context=f"{version}:val_vs_test")
    assert_no_leakage(train_recs, val_recs, context=f"{version}:train_vs_val")


def _export_ppocr_det_txt(records: Sequence[ImageRecord], out_txt: Path, ignore_token: str = "###") -> dict[str, int]:
    """Write PaddleOCR detection annotation file (`image_path\\t[json_boxes]`)."""
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    box_count = 0
    for rec in records:
        anns = []
        for reg in rec.regions:
            anns.append(
                {
                    "transcription": ignore_token if reg.ignore else reg.text,
                    "points": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in reg.points],
                }
            )
            box_count += 1
        lines.append(f"{rec.image_path}\t{json.dumps(anns, ensure_ascii=False)}")
    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"images": len(records), "boxes": box_count}


def _stratified_allocate_new(
    new_records: list[ImageRecord],
    test_ratio_new: float,
    val_ratio: float,
    seed: int,
    test_min_new: int = 0,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """Deterministically carve (new_train, new_val, new_test) stratified by source_category + domain."""
    if not new_records:
        return [], [], []
    rng = random.Random(seed)
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in new_records:
        key = f"{rec.meta.get('source_category', 'public')}::{rec.domain}"
        groups[key].append(rec)

    new_test: list[ImageRecord] = []
    rem_all: list[ImageRecord] = []
    for key in sorted(groups.keys()):
        items = list(groups[key])
        rng.shuffle(items)
        t_cnt = int(round(len(items) * test_ratio_new))
        if len(items) >= 2 and test_ratio_new > 0 and t_cnt == 0 and test_min_new > 0:
            t_cnt = min(test_min_new, len(items) - 1)
        t_cnt = min(t_cnt, max(0, len(items) - 1)) if len(items) >= 2 else 0
        new_test.extend(items[:t_cnt])
        rem_all.extend(items[t_cnt:])

    # Guarantee requested test_min_new globally if total new samples allows leaving >=1 for train
    if test_min_new > 0 and len(new_test) < test_min_new and len(rem_all) >= 2:
        need = min(test_min_new - len(new_test), len(rem_all) - 1)
        rng.shuffle(rem_all)
        new_test.extend(rem_all[:need])
        rem_all = rem_all[need:]

    # Split remaining into val and train stratified by source_category
    rem_groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in rem_all:
        rem_groups[str(rec.meta.get("source_category", "public"))].append(rec)

    new_val: list[ImageRecord] = []
    new_train: list[ImageRecord] = []
    for key in sorted(rem_groups.keys()):
        items = list(rem_groups[key])
        rng.shuffle(items)
        v_cnt = int(round(len(items) * val_ratio))
        if len(items) >= 2 and val_ratio > 0 and v_cnt == 0:
            v_cnt = 1
        v_cnt = min(v_cnt, max(0, len(items) - 1))
        new_val.extend(items[:v_cnt])
        new_train.extend(items[v_cnt:])

    return new_train, new_val, new_test


def _hash_records_manifest(path: Path) -> str:
    return sha256_file(path)


def _format_markdown_report(manifest: dict[str, Any]) -> str:
    src = manifest["source_composition"]["overall"]["categories"]
    splits = manifest["splits"]
    delta_src = manifest["source_composition"]["delta_new"]["categories"]
    lines = [
        f"# 数据集版本快照：{manifest['version']}",
        "",
        f"- **父版本**：`{manifest.get('parent_version') or '无（初始版本）'}`",
        f"- **创建时间 (UTC)**：`{manifest['created_at']}`",
        f"- **本轮新增已标注样本**：**`{manifest['delta_new_count']}`**（增量并入测试集：`{manifest['delta_test_count']}`，并入训练/验证：`{manifest['delta_train_val_count']}`）",
        f"- **防泄漏校验**：`train ∩ test = 0`、`val ∩ test = 0`、`train ∩ val = 0`、`prev_test ⊆ curr_test`（**通过**）",
        f"- **说明**：{manifest.get('notes', '-')}",
        "",
        "## 一、全量样本来源构成",
        "",
        "| 来源类别 | 总样本数 | 占比 | 训练集 | 验证集 | 增量测试集 | 本轮新增 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in SOURCE_CATEGORIES:
        all_c = src[cat]
        tr_c = manifest["source_composition"]["train"]["categories"][cat]
        va_c = manifest["source_composition"]["val"]["categories"][cat]
        te_c = manifest["source_composition"]["test"]["categories"][cat]
        dl_c = delta_src[cat]
        lines.append(
            f"| {all_c['label_zh']} (`{cat}`) | {all_c['count']} | {all_c['ratio_pct']:.2f}% | "
            f"{tr_c['count']} | {va_c['count']} | {te_c['count']} | +{dl_c['count']} |"
        )

    lines.extend(
        [
            "",
            "## 二、数据集切分与可训练产物",
            "",
            "| Split | 图像数 | 有效框 | 忽略框 | YOLO-OBB | PaddleOCR Det | PaddleOCR Rec |",
            "| :--- | :---: | :---: | :---: | :--- | :--- | :--- |",
        ]
    )
    for sp in ("train", "val", "test"):
        st = splits[sp]
        lines.append(
            f"| `{sp}` | {st['images']} | {st['regions']['valid_boxes']} | {st['regions']['ignore_boxes']} | "
            f"`yolo_obb/labels/{sp}/` ({st['yolo_boxes']} boxes) | "
            f"`ppocr_det/{sp}_gt.txt` | `ppocr_rec/{sp}_gt.txt` ({st['rec_crops']} crops) |"
        )

    lines.extend(
        [
            "",
            "## 三、防篡改清单校验（SHA-256）",
            "",
            "```text",
        ]
    )
    for rel, digest in sorted(manifest["sha256_manifest"].items()):
        lines.append(f"{digest}  {rel}")
    lines.append("```")
    return "\n".join(lines) + "\n"


def _update_version_registry(registry_path: Path, manifest: dict[str, Any]) -> None:
    if registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        reg = {"latest_version": None, "updated_at": None, "versions": []}

    src_cats = manifest["source_composition"]["overall"]["categories"]
    summary = {
        "version": manifest["version"],
        "parent_version": manifest.get("parent_version"),
        "created_at": manifest["created_at"],
        "total_images": manifest["total_images"],
        "train_images": manifest["splits"]["train"]["images"],
        "val_images": manifest["splits"]["val"]["images"],
        "test_images": manifest["splits"]["test"]["images"],
        "delta_new_count": manifest["delta_new_count"],
        "delta_test_count": manifest["delta_test_count"],
        "source_counts": {c: src_cats[c]["count"] for c in SOURCE_CATEGORIES},
        "source_pcts": {c: src_cats[c]["ratio_pct"] for c in SOURCE_CATEGORIES},
        "snapshot_dir": manifest["snapshot_dir"],
        "leakage_verified": True,
        "notes": manifest.get("notes", ""),
    }
    versions = [v for v in reg.get("versions", []) if v["version"] != manifest["version"]]
    versions.append(summary)
    reg["versions"] = versions
    reg["latest_version"] = manifest["version"]
    reg["updated_at"] = _utc_now()
    save_json(reg, registry_path)


def publish_dataset_version(
    version: str,
    new_records: list[ImageRecord],
    repo_root: Path,
    cfg: dict[str, Any],
    parent_version: str | None = None,
    versions_root: Path | None = None,
    test_ratio_new: float = 0.15,
    val_ratio: float = 0.15,
    test_min_new: int = 1,
    seed: int = 42,
    default_source_category: str = "public",
    seed_test_records: list[ImageRecord] | None = None,
    skip_crops: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """Create an immutable, leakage-free dataset version snapshot with incremental test growth."""
    vroot = versions_root or (repo_root / "data" / "versions")
    vdir = vroot / version
    if vdir.exists():
        raise RuntimeError(f"Dataset version snapshot already exists (immutable): {vdir}")

    # Load previous version splits if chaining from a parent version
    prev_train: list[ImageRecord] = []
    prev_val: list[ImageRecord] = []
    prev_test: list[ImageRecord] = []
    if parent_version:
        pdir = vroot / parent_version / "manifests"
        if not pdir.exists():
            raise FileNotFoundError(f"Parent version manifests not found: {pdir}")
        prev_train = read_jsonl(pdir / "train.jsonl")
        prev_val = read_jsonl(pdir / "val.jsonl")
        prev_test = read_jsonl(pdir / "test.jsonl")

    # Optional external frozen test records (e.g., eval_frozen.jsonl) seeded into v0 test
    if not prev_test and seed_test_records:
        for r in seed_test_records:
            r.meta.setdefault("source_category", infer_source_category(r, default_source_category))
            r.meta["added_in_version"] = version
            r.meta["split_role"] = "test"
        prev_test, _ = deduplicate_records(seed_test_records)

    seen_ids = {r.image_id for r in prev_train + prev_val + prev_test}
    seen_hashes = {r.sha256 for r in prev_train + prev_val + prev_test}

    # Normalize source categories and deduplicate incoming annotated batch
    dedup_incoming, dup_in_batch = deduplicate_records(new_records)
    delta_new: list[ImageRecord] = []
    skipped_already_seen = 0
    for rec in dedup_incoming:
        if rec.image_id in seen_ids or rec.sha256 in seen_hashes:
            skipped_already_seen += 1
            continue
        rec.meta["source_category"] = infer_source_category(rec, default_source_category)
        rec.meta["added_in_version"] = version
        delta_new.append(rec)
        seen_ids.add(rec.image_id)
        seen_hashes.add(rec.sha256)

    # Incremental test growth ONLY from newly added records; previous test NEVER shrinks!
    # Also note: if seed_test_records was explicitly provided on v0, avoid double-carving new test unless desired.
    effective_test_ratio = 0.0 if (not parent_version and seed_test_records and test_min_new == 0) else test_ratio_new
    new_train, new_val, new_test = _stratified_allocate_new(
        new_records=delta_new,
        test_ratio_new=effective_test_ratio,
        val_ratio=val_ratio,
        seed=seed,
        test_min_new=0 if (not parent_version and seed_test_records) else test_min_new,
    )

    for r in new_train:
        r.meta["split_role"] = "train"
    for r in new_val:
        r.meta["split_role"] = "val"
    for r in new_test:
        r.meta["split_role"] = "test"

    curr_train = prev_train + new_train
    curr_val = prev_val + new_val
    curr_test = prev_test + new_test

    # Strict invariant checks BEFORE exporting any trainable files
    prev_test_hashes = {r.sha256 for r in prev_test}
    curr_test_hashes = {r.sha256 for r in curr_test}
    if not prev_test_hashes.issubset(curr_test_hashes):
        raise RuntimeError(f"[{version}] Monotonic test-set invariant violated!")
    _assert_pairwise_disjoint(curr_train, curr_val, curr_test, version)

    # Write canonical manifests
    mdir = vdir / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(curr_train + curr_val + curr_test, mdir / "all.jsonl")
    write_jsonl(curr_train, mdir / "train.jsonl")
    write_jsonl(curr_val, mdir / "val.jsonl")
    write_jsonl(curr_test, mdir / "test.jsonl")
    write_jsonl(delta_new, mdir / "delta_new.jsonl")
    write_jsonl(new_test, mdir / "delta_test.jsonl")
    write_jsonl(new_train + new_val, mdir / "delta_train_val.jsonl")

    # Export trainable YOLO-OBB (`images/{train,val,test}`, `labels/{train,val,test}`, `dataset.yaml`)
    lcfg = cfg["canonical_labels"]
    icfg = cfg["inference"]
    yolo_dir = vdir / "yolo_obb"
    yolo_stats: dict[str, dict[str, int]] = {}
    for split_name, recs in (("train", curr_train), ("val", curr_val), ("test", curr_test)):
        yolo_stats[split_name] = export_yolo_obb(
            records=recs,
            repo_root=repo_root,
            out_dir=yolo_dir,
            split_name=split_name,
            single_class=bool(lcfg.get("yolo_single_class", True)),
            class_names=list(lcfg.get("yolo_class_names", ["text"])),
        )
    # Ensure dataset.yaml explicitly declares train/val/test
    names = list(lcfg.get("yolo_class_names", ["text"]))
    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(names)])
    (yolo_dir / "dataset.yaml").write_text(
        f"path: {yolo_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names_block}\n",
        encoding="utf-8",
    )

    # Export trainable PaddleOCR Det & Rec formats
    det_dir = vdir / "ppocr_det"
    rec_dir = vdir / "ppocr_rec"
    crops_dir = repo_root / cfg["paths"]["crops_dir"]
    det_stats: dict[str, dict[str, int]] = {}
    rec_stats: dict[str, dict[str, int]] = {}
    ignore_tok = str(lcfg.get("ignore_token", "###"))
    for split_name, recs in (("train", curr_train), ("val", curr_val), ("test", curr_test)):
        det_stats[split_name] = _export_ppocr_det_txt(recs, det_dir / f"{split_name}_gt.txt", ignore_token=ignore_tok)
        if skip_crops:
            rec_stats[split_name] = {"crops": 0, "skipped": 0}
        else:
            rec_stats[split_name] = export_ppocr_rec(
                records=recs,
                repo_root=repo_root,
                crops_dir=crops_dir,
                label_txt_path=rec_dir / f"{split_name}_gt.txt",
                padding_ratio=float(icfg.get("crop_padding_ratio", 0.05)),
                auto_rotate_vertical=bool(icfg.get("auto_rotate_vertical", True)),
                vertical_hw_ratio=float(icfg.get("vertical_hw_ratio", 1.5)),
            )

    # Build SHA-256 manifest for integrity verification
    sha_entries: dict[str, str] = {}
    for rel in (
        "manifests/all.jsonl",
        "manifests/train.jsonl",
        "manifests/val.jsonl",
        "manifests/test.jsonl",
        "manifests/delta_new.jsonl",
        "manifests/delta_test.jsonl",
        "yolo_obb/dataset.yaml",
        "ppocr_det/train_gt.txt",
        "ppocr_det/val_gt.txt",
        "ppocr_det/test_gt.txt",
    ):
        fpath = vdir / rel
        if fpath.exists():
            sha_entries[rel] = _hash_records_manifest(fpath)
    (mdir / "sha256sums.txt").write_text(
        "\n".join(f"{h}  {p}" for p, h in sorted(sha_entries.items())) + "\n",
        encoding="utf-8",
    )

    all_curr = curr_train + curr_val + curr_test
    manifest: dict[str, Any] = {
        "version": version,
        "parent_version": parent_version,
        "created_at": _utc_now(),
        "snapshot_dir": vdir.as_posix(),
        "notes": notes,
        "seed": seed,
        "test_ratio_new": test_ratio_new,
        "val_ratio": val_ratio,
        "total_images": len(all_curr),
        "delta_new_count": len(delta_new),
        "delta_test_count": len(new_test),
        "delta_train_val_count": len(new_train) + len(new_val),
        "dedup_dropped_in_batch": dup_in_batch,
        "skipped_already_seen": skipped_already_seen,
        "leakage_verified": True,
        "prev_test_preserved_count": len(prev_test),
        "source_composition": {
            "overall": compute_source_breakdown(all_curr),
            "train": compute_source_breakdown(curr_train),
            "val": compute_source_breakdown(curr_val),
            "test": compute_source_breakdown(curr_test),
            "delta_new": compute_source_breakdown(delta_new),
            "delta_test": compute_source_breakdown(new_test),
        },
        "splits": {
            "train": {
                "images": len(curr_train),
                "yolo_boxes": yolo_stats["train"]["boxes"],
                "rec_crops": rec_stats["train"]["crops"],
                "regions": compute_region_stats(curr_train),
            },
            "val": {
                "images": len(curr_val),
                "yolo_boxes": yolo_stats["val"]["boxes"],
                "rec_crops": rec_stats["val"]["crops"],
                "regions": compute_region_stats(curr_val),
            },
            "test": {
                "images": len(curr_test),
                "yolo_boxes": yolo_stats["test"]["boxes"],
                "rec_crops": rec_stats["test"]["crops"],
                "regions": compute_region_stats(curr_test),
            },
        },
        "trainable_paths": {
            "yolo_dataset_yaml": (yolo_dir / "dataset.yaml").as_posix(),
            "ppocr_det_dir": det_dir.as_posix(),
            "ppocr_rec_dir": rec_dir.as_posix(),
            "ppocr_crops_dir": crops_dir.as_posix(),
        },
        "sha256_manifest": sha_entries,
        "code_version": get_code_version(repo_root)["version_tag"],
        "pii_audit": audit_records_pii(all_curr, apply_redaction=False),
    }
    save_json(manifest, vdir / "snapshot_manifest.json")
    (vdir / "SNAPSHOT_REPORT.md").write_text(_format_markdown_report(manifest), encoding="utf-8")
    _update_version_registry(vroot / "registry.json", manifest)
    return manifest


def publish_presplit_version(
    version: str,
    train_pool_records: list[ImageRecord],
    test_new_records: list[ImageRecord],
    repo_root: Path,
    cfg: dict[str, Any],
    parent_version: str | None = None,
    versions_root: Path | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
    skip_crops: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """Publish an immutable snapshot from pre-split staging `train` and `test` buffers.

    Preserves all previous version splits monotonically (`prev_test ⊆ curr_test`) and
    carves `val` deterministically from newly added `train_pool_records` while enforcing
    strict pairwise disjointness across train / val / test.
    """
    vroot = versions_root or (repo_root / "data" / "versions")
    vdir = vroot / version
    if vdir.exists():
        raise RuntimeError(f"Dataset version snapshot already exists (immutable): {vdir}")

    prev_train: list[ImageRecord] = []
    prev_val: list[ImageRecord] = []
    prev_test: list[ImageRecord] = []
    if parent_version:
        pdir = vroot / parent_version / "manifests"
        if not pdir.exists():
            raise FileNotFoundError(f"Parent version manifests not found: {pdir}")
        prev_train = read_jsonl(pdir / "train.jsonl")
        prev_val = read_jsonl(pdir / "val.jsonl")
        prev_test = read_jsonl(pdir / "test.jsonl")

    seen_ids = {r.image_id for r in prev_train + prev_val + prev_test}
    seen_hashes = {r.sha256 for r in prev_train + prev_val + prev_test}

    dedup_test, dup_test = deduplicate_records(test_new_records)
    new_test: list[ImageRecord] = []
    skipped = 0
    for rec in dedup_test:
        if rec.image_id in seen_ids or rec.sha256 in seen_hashes:
            skipped += 1
            continue
        rec.meta["source_category"] = infer_source_category(rec, "initial_self")
        rec.meta["added_in_version"] = version
        rec.meta["split_role"] = "test"
        new_test.append(rec)
        seen_ids.add(rec.image_id)
        seen_hashes.add(rec.sha256)

    dedup_train_pool, dup_train = deduplicate_records(train_pool_records)
    new_train_pool: list[ImageRecord] = []
    for rec in dedup_train_pool:
        if rec.image_id in seen_ids or rec.sha256 in seen_hashes:
            skipped += 1
            continue
        rec.meta["source_category"] = infer_source_category(rec, "initial_self")
        rec.meta["added_in_version"] = version
        new_train_pool.append(rec)
        seen_ids.add(rec.image_id)
        seen_hashes.add(rec.sha256)

    # Split incoming train_pool into train + val (stratified by source_category)
    new_train, new_val, _ = _stratified_allocate_new(
        new_records=new_train_pool,
        test_ratio_new=0.0,
        val_ratio=val_ratio,
        seed=seed,
        test_min_new=0,
    )
    for r in new_train:
        r.meta["split_role"] = "train"
    for r in new_val:
        r.meta["split_role"] = "val"

    curr_train = prev_train + new_train
    curr_val = prev_val + new_val
    curr_test = prev_test + new_test
    delta_new = new_train + new_val + new_test

    if not curr_train and not curr_val and not curr_test:
        raise RuntimeError("Staging buffer is empty; nothing to publish.")

    prev_test_hashes = {r.sha256 for r in prev_test}
    curr_test_hashes = {r.sha256 for r in curr_test}
    if not prev_test_hashes.issubset(curr_test_hashes):
        raise RuntimeError(f"[{version}] Monotonic test-set invariant violated!")
    _assert_pairwise_disjoint(curr_train, curr_val, curr_test, version)

    mdir = vdir / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(curr_train + curr_val + curr_test, mdir / "all.jsonl")
    write_jsonl(curr_train, mdir / "train.jsonl")
    write_jsonl(curr_val, mdir / "val.jsonl")
    write_jsonl(curr_test, mdir / "test.jsonl")
    write_jsonl(delta_new, mdir / "delta_new.jsonl")
    write_jsonl(new_test, mdir / "delta_test.jsonl")
    write_jsonl(new_train + new_val, mdir / "delta_train_val.jsonl")

    lcfg = cfg["canonical_labels"]
    icfg = cfg["inference"]
    yolo_dir = vdir / "yolo_obb"
    yolo_stats: dict[str, dict[str, int]] = {}
    for split_name, recs in (("train", curr_train), ("val", curr_val), ("test", curr_test)):
        yolo_stats[split_name] = export_yolo_obb(
            records=recs,
            repo_root=repo_root,
            out_dir=yolo_dir,
            split_name=split_name,
            single_class=bool(lcfg.get("yolo_single_class", True)),
            class_names=list(lcfg.get("yolo_class_names", ["text"])),
        )
    names = list(lcfg.get("yolo_class_names", ["text"]))
    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(names)])
    (yolo_dir / "dataset.yaml").write_text(
        f"path: {yolo_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names_block}\n",
        encoding="utf-8",
    )

    det_dir = vdir / "ppocr_det"
    rec_dir = vdir / "ppocr_rec"
    crops_dir = repo_root / cfg["paths"]["crops_dir"]
    det_stats: dict[str, dict[str, int]] = {}
    rec_stats: dict[str, dict[str, int]] = {}
    ignore_tok = str(lcfg.get("ignore_token", "###"))
    for split_name, recs in (("train", curr_train), ("val", curr_val), ("test", curr_test)):
        det_stats[split_name] = _export_ppocr_det_txt(recs, det_dir / f"{split_name}_gt.txt", ignore_token=ignore_tok)
        if skip_crops:
            rec_stats[split_name] = {"crops": 0, "skipped": 0}
        else:
            rec_stats[split_name] = export_ppocr_rec(
                records=recs,
                repo_root=repo_root,
                crops_dir=crops_dir,
                label_txt_path=rec_dir / f"{split_name}_gt.txt",
                padding_ratio=float(icfg.get("crop_padding_ratio", 0.05)),
                auto_rotate_vertical=bool(icfg.get("auto_rotate_vertical", True)),
                vertical_hw_ratio=float(icfg.get("vertical_hw_ratio", 1.5)),
            )

    sha_entries: dict[str, str] = {}
    for rel in (
        "manifests/all.jsonl",
        "manifests/train.jsonl",
        "manifests/val.jsonl",
        "manifests/test.jsonl",
        "manifests/delta_new.jsonl",
        "manifests/delta_test.jsonl",
        "yolo_obb/dataset.yaml",
        "ppocr_det/train_gt.txt",
        "ppocr_det/val_gt.txt",
        "ppocr_det/test_gt.txt",
    ):
        fpath = vdir / rel
        if fpath.exists():
            sha_entries[rel] = _hash_records_manifest(fpath)
    (mdir / "sha256sums.txt").write_text(
        "\n".join(f"{h}  {p}" for p, h in sorted(sha_entries.items())) + "\n",
        encoding="utf-8",
    )

    all_curr = curr_train + curr_val + curr_test
    manifest: dict[str, Any] = {
        "version": version,
        "parent_version": parent_version,
        "created_at": _utc_now(),
        "snapshot_dir": vdir.as_posix(),
        "notes": notes,
        "seed": seed,
        "test_ratio_new": None,
        "val_ratio": val_ratio,
        "total_images": len(all_curr),
        "delta_new_count": len(delta_new),
        "delta_test_count": len(new_test),
        "delta_train_val_count": len(new_train) + len(new_val),
        "dedup_dropped_in_batch": dup_train + dup_test,
        "skipped_already_seen": skipped,
        "leakage_verified": True,
        "prev_test_preserved_count": len(prev_test),
        "source_composition": {
            "overall": compute_source_breakdown(all_curr),
            "train": compute_source_breakdown(curr_train),
            "val": compute_source_breakdown(curr_val),
            "test": compute_source_breakdown(curr_test),
            "delta_new": compute_source_breakdown(delta_new),
            "delta_test": compute_source_breakdown(new_test),
        },
        "splits": {
            "train": {
                "images": len(curr_train),
                "yolo_boxes": yolo_stats["train"]["boxes"],
                "rec_crops": rec_stats["train"]["crops"],
                "regions": compute_region_stats(curr_train),
            },
            "val": {
                "images": len(curr_val),
                "yolo_boxes": yolo_stats["val"]["boxes"],
                "rec_crops": rec_stats["val"]["crops"],
                "regions": compute_region_stats(curr_val),
            },
            "test": {
                "images": len(curr_test),
                "yolo_boxes": yolo_stats["test"]["boxes"],
                "rec_crops": rec_stats["test"]["crops"],
                "regions": compute_region_stats(curr_test),
            },
        },
        "trainable_paths": {
            "yolo_dataset_yaml": (yolo_dir / "dataset.yaml").as_posix(),
            "ppocr_det_dir": det_dir.as_posix(),
            "ppocr_rec_dir": rec_dir.as_posix(),
            "ppocr_crops_dir": crops_dir.as_posix(),
        },
        "sha256_manifest": sha_entries,
        "code_version": get_code_version(repo_root)["version_tag"],
        "pii_audit": audit_records_pii(all_curr, apply_redaction=False),
    }
    save_json(manifest, vdir / "snapshot_manifest.json")
    (vdir / "SNAPSHOT_REPORT.md").write_text(_format_markdown_report(manifest), encoding="utf-8")
    _update_version_registry(vroot / "registry.json", manifest)
    return manifest


def list_version_rows(versions_root: str | Path = "data/versions") -> list[list[Any]]:
    reg_path = Path(versions_root) / "registry.json"
    if not reg_path.exists():
        return []
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    rows: list[list[Any]] = []
    for v in reg.get("versions", []):
        sc = v.get("source_counts", {})
        sp = v.get("source_pcts", {})
        rows.append(
            [
                v["version"],
                v.get("parent_version") or "-",
                v.get("total_images", 0),
                v.get("train_images", 0),
                v.get("val_images", 0),
                f"{v.get('test_images', 0)} (+{v.get('delta_test_count', 0)})",
                f"{sc.get('initial_self', 0)} ({sp.get('initial_self', 0):.1f}%)",
                f"{sc.get('public', 0)} ({sp.get('public', 0):.1f}%)",
                f"{sc.get('online_reflow', 0)} ({sp.get('online_reflow', 0):.1f}%)",
                "PASS" if v.get("leakage_verified") else "FAIL",
            ]
        )
    return rows


def load_ls_export_as_records(
    ls_export_json: Path,
    repo_root: Path,
    default_source_category: str = "online_reflow",
    ignore_token: str = "###",
) -> list[ImageRecord]:
    """Parse a raw Label Studio JSON export file into canonical ImageRecords."""
    from src.common import get_image_size, sha256_file, to_posix_rel
    from src.ls_bridge.converters import ls_results_to_regions

    raw_tasks = json.loads(ls_export_json.read_text(encoding="utf-8"))
    records: list[ImageRecord] = []
    for task in raw_tasks:
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled", False)]
        if not anns:
            continue
        data = task.get("data", {})
        img_ref = str(data.get("image", ""))
        if img_ref.startswith("/data/local-files/?d="):
            rel = img_ref.split("?d=", 1)[1].lstrip("/")
            img_path = repo_root / "data" / rel
        else:
            img_path = Path(img_ref) if Path(img_ref).is_absolute() else (repo_root / img_ref)
        if not img_path.exists():
            continue
        width, height = get_image_size(img_path)
        latest = sorted(anns, key=lambda a: str(a.get("updated_at", "")))[-1]
        regions = ls_results_to_regions(
            results=latest.get("result", []),
            image_width=width,
            image_height=height,
            source="human",
            ignore_token=ignore_token,
        )
        image_id = str(data.get("image_id") or img_path.stem)
        domain = str(data.get("domain") or "label_studio")
        src_cat = str(data.get("source_category") or "")
        meta: dict[str, Any] = {
            "ls_task_id": task.get("id"),
            "annotation_source": "human",
            "review_bucket": data.get("review_bucket", ""),
        }
        if src_cat in SOURCE_CATEGORIES:
            meta["source_category"] = src_cat
        rec = ImageRecord(
            image_id=image_id,
            image_path=to_posix_rel(img_path, repo_root),
            width=width,
            height=height,
            sha256=sha256_file(img_path),
            domain=domain,
            original_split="label_studio",
            regions=regions,
            meta=meta,
        )
        rec.meta["source_category"] = infer_source_category(rec, default_source_category)
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish an immutable reusable dataset version snapshot")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--version", required=True, help="e.g. v0, v1, v2, v3")
    parser.add_argument("--parent-version", default=None)
    parser.add_argument("--input-manifest", default=None, help="Canonical JSONL manifest of annotated samples")
    parser.add_argument("--ls-export-json", default=None, help="Raw Label Studio JSON export file")
    parser.add_argument("--seed-test-manifest", default=None, help="Optional initial frozen test JSONL to seed v0 test")
    parser.add_argument("--source-category", default="public", choices=SOURCE_CATEGORIES, help="Fallback source category")
    parser.add_argument("--test-ratio-new", type=float, default=0.15)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-min-new", type=int, default=1)
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if not args.input_manifest and not args.ls_export_json:
        raise ValueError("Specify either --input-manifest or --ls-export-json")

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    if args.ls_export_json:
        incoming = load_ls_export_as_records(
            Path(args.ls_export_json),
            repo_root,
            default_source_category=args.source_category,
            ignore_token=str(cfg["canonical_labels"]["ignore_token"]),
        )
    else:
        incoming = read_jsonl(Path(args.input_manifest))

    seed_test = read_jsonl(Path(args.seed_test_manifest)) if args.seed_test_manifest else None
    manifest = publish_dataset_version(
        version=args.version,
        new_records=incoming,
        repo_root=repo_root,
        cfg=cfg,
        parent_version=args.parent_version,
        test_ratio_new=args.test_ratio_new,
        val_ratio=args.val_ratio,
        test_min_new=args.test_min_new,
        seed=int(cfg["project"]["seed"]),
        default_source_category=args.source_category,
        seed_test_records=seed_test,
        skip_crops=args.skip_crops,
        notes=args.notes,
    )
    print(
        f"Published dataset version {manifest['version']}: "
        f"total={manifest['total_images']} "
        f"(train={manifest['splits']['train']['images']}, val={manifest['splits']['val']['images']}, "
        f"test={manifest['splits']['test']['images']}, +{manifest['delta_test_count']} test delta) "
        f"sources={manifest['source_composition']['overall']['categories']}"
    )


if __name__ == "__main__":
    main()
