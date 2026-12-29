"""Prepare user-specified v0/v1 data lineage:

- Current dataset (total_text):
    * 20 images as simulated initial self-collected cold-start (`initial_self`),
      exported WITH GT as Label Studio pre-annotations (`v0_cold_start_ls_import.json`).
    * 5 additional images from 5 DISTINCT imaging-condition strata as initial `test` (`initial_self`).
    * Remaining 1,527 images saved as `pool_online_reflow.jsonl` (`online_reflow`).
- Second public dataset (svt or ctw1500):
    * 10 images stratified across imaging conditions tagged `public` (`v1_public_10.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from src.common import (
    ImageRecord,
    assert_no_leakage,
    load_yaml,
    read_jsonl,
    save_json,
    write_jsonl,
)
from src.ingest.imaging_conditions import analyze_imaging_conditions
from src.ls_bridge.converters import make_ls_task_payload, write_ls_import_json


def _select_distinct_strata(records: list[ImageRecord], k: int, seed: int = 42) -> list[ImageRecord]:
    """Pick k images from k distinct imaging-condition strata (falling back to round-robin)."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        # Use brightness x sharpness x contrast for richer visual imaging diversity
        im = rec.meta.get("imaging", {})
        key = f"{im.get('brightness_bucket', 'norm')}__{im.get('sharpness_bucket', 'sharp')}__{im.get('contrast_bucket', 'hc')}"
        by_stratum[key].append(rec)

    for items in by_stratum.values():
        rng.shuffle(items)

    keys = sorted(by_stratum.keys())
    rng.shuffle(keys)

    selected: list[ImageRecord] = []
    idx = 0
    while len(selected) < k:
        added = False
        for key in keys:
            bucket = by_stratum[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= k:
                    break
        if not added:
            break
        idx += 1
    return selected


def prepare_self_cold_start_and_reflow(
    total_text_manifest: Path,
    repo_root: Path,
    out_manifests_dir: Path,
    n_cold: int = 20,
    n_test: int = 5,
    seed: int = 42,
) -> dict:
    all_recs = read_jsonl(total_text_manifest)
    if not all_recs:
        raise RuntimeError(f"Empty manifest: {total_text_manifest}")

    # Ensure imaging conditions exist
    if "imaging" not in all_recs[0].meta:
        all_recs, _ = analyze_imaging_conditions(all_recs, repo_root)

    # 1) Pick 5 test images from 5 DIFFERENT imaging-condition strata
    test_5 = _select_distinct_strata(all_recs, k=n_test, seed=seed)
    used_hashes = {r.sha256 for r in test_5}
    used_ids = {r.image_id for r in test_5}
    remaining_after_test = [r for r in all_recs if r.sha256 not in used_hashes and r.image_id not in used_ids]

    # 2) Pick 20 cold-start images covering diverse imaging conditions
    cold_20 = _select_distinct_strata(remaining_after_test, k=n_cold, seed=seed + 7)
    used_hashes |= {r.sha256 for r in cold_20}
    used_ids |= {r.image_id for r in cold_20}
    reflow_pool = [r for r in all_recs if r.sha256 not in used_hashes and r.image_id not in used_ids]

    for r in test_5:
        r.meta["source_category"] = "initial_self"
        r.meta["review_bucket"] = "initial_self_test"
        r.meta["annotation_source"] = "gt_simulated_self"
    for r in cold_20:
        r.meta["source_category"] = "initial_self"
        r.meta["review_bucket"] = "initial_self_cold_start"
        r.meta["annotation_source"] = "gt_preannotation"
    for r in reflow_pool:
        r.meta["source_category"] = "online_reflow"
        r.meta["review_bucket"] = "simulated_online_reflow_pool"

    assert_no_leakage(cold_20, test_5, context="cold_20_vs_test_5")
    assert_no_leakage(reflow_pool, test_5, context="reflow_vs_test_5")
    assert_no_leakage(reflow_pool, cold_20, context="reflow_vs_cold_20")

    out_manifests_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(cold_20, out_manifests_dir / "v0_self_cold_20.jsonl")
    write_jsonl(test_5, out_manifests_dir / "v0_self_test_5.jsonl")
    write_jsonl(reflow_pool, out_manifests_dir / "pool_online_reflow.jsonl")

    # Export 20 cold-start samples WITH GT as Label Studio pre-annotations!
    ls_tasks = []
    for r in cold_20:
        task = make_ls_task_payload(
            r,
            model_version="gt_preannotation",
            predicted_regions=r.regions,
            prediction_score=1.0,
            uncertainty_score=0.0,
            review_bucket="initial_self_cold_start",
        )
        task["data"]["source_category"] = "initial_self"
        task["data"]["imaging_stratum"] = r.meta.get("stratum", "")
        ls_tasks.append(task)
    ls_json_path = out_manifests_dir / "v0_cold_start_ls_import.json"
    write_ls_import_json(ls_tasks, ls_json_path)

    test_conditions = [
        {
            "image_id": r.image_id,
            "image_path": r.image_path,
            "imaging": r.meta.get("imaging", {}),
        }
        for r in test_5
    ]
    summary = {
        "cold_start_count": len(cold_20),
        "test_count": len(test_5),
        "reflow_pool_count": len(reflow_pool),
        "ls_preannotation_json": ls_json_path.as_posix(),
        "test_imaging_conditions": test_conditions,
    }
    save_json(summary, out_manifests_dir / "v0_self_plan_summary.json")
    return summary


def select_public_subset(
    public_manifest: Path,
    repo_root: Path,
    out_path: Path,
    k: int = 10,
    seed: int = 42,
) -> list[ImageRecord]:
    recs = read_jsonl(public_manifest)
    if not recs:
        raise RuntimeError(f"Empty public manifest: {public_manifest}")
    recs, _ = analyze_imaging_conditions(recs, repo_root)
    # Prefer images with >=1 valid text box so every public sample is genuinely trainable
    with_text = [r for r in recs if any(not reg.ignore for reg in r.regions)]
    pool = with_text if len(with_text) >= k else recs
    chosen = _select_distinct_strata(pool, k=k, seed=seed)
    for r in chosen:
        r.meta["source_category"] = "public"
        r.meta["review_bucket"] = "public_seed"
    write_jsonl(chosen, out_path)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Build exact 20+5 self cold-start + reflow pool + 10 public subset")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--total-text-manifest", default="data/manifests/canonical_all.jsonl")
    parser.add_argument("--public-manifest", default=None)
    parser.add_argument("--n-cold", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=5)
    parser.add_argument("--n-public", type=int, default=10)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    mdir = repo_root / cfg["paths"]["manifests_dir"]
    seed = int(cfg["project"]["seed"])

    if args.public_manifest:
        chosen = select_public_subset(Path(args.public_manifest), repo_root, mdir / "v1_public_10.jsonl", k=args.n_public, seed=seed)
        print(f"Selected {len(chosen)} public samples -> {mdir / 'v1_public_10.jsonl'}")
    else:
        summary = prepare_self_cold_start_and_reflow(
            Path(args.total_text_manifest),
            repo_root,
            mdir,
            n_cold=args.n_cold,
            n_test=args.n_test,
            seed=seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
