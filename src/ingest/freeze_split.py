"""Stratified frozen evaluation split + cold-start / reflow pool builder."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from src.common import (
    ImageRecord,
    assert_no_leakage,
    load_yaml,
    read_jsonl,
    save_json,
    sha256_file,
    write_jsonl,
)
from src.ingest.convert import deduplicate_records


def build_splits(
    records: list[ImageRecord],
    seed: int = 42,
    eval_ratio_per_domain: float = 0.2,
    eval_max_per_domain: int = 200,
    eval_min_per_domain: int = 10,
    cold_start_domains: list[str] | None = None,
    cold_start_size: int = 300,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """Split canonical pool into (eval_frozen, cold_start_pool, reflow_pool)."""
    rng = random.Random(seed)
    deduped, _ = deduplicate_records(records)

    by_domain: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in deduped:
        by_domain[rec.domain].append(rec)

    eval_frozen: list[ImageRecord] = []
    remaining: list[ImageRecord] = []

    for domain in sorted(by_domain.keys()):
        items = list(by_domain[domain])
        rng.shuffle(items)
        target_eval = int(round(len(items) * eval_ratio_per_domain))
        target_eval = max(eval_min_per_domain, min(eval_max_per_domain, target_eval))
        # Always reserve at least half the domain for train/reflow on tiny datasets
        target_eval = min(target_eval, max(1, len(items) // 2))
        eval_frozen.extend(items[:target_eval])
        remaining.extend(items[target_eval:])

    cold_domains = set(cold_start_domains or [])
    cold_candidates = [r for r in remaining if r.domain in cold_domains] if cold_domains else list(remaining)
    other_candidates = [r for r in remaining if r.domain not in cold_domains] if cold_domains else []
    rng.shuffle(cold_candidates)
    rng.shuffle(other_candidates)

    if not cold_candidates:
        # Fallback if configured domain names do not match ingested domains
        cold_candidates = other_candidates
        other_candidates = []

    cold_n = min(cold_start_size, len(cold_candidates))
    cold_start_pool = cold_candidates[:cold_n]
    reflow_pool = cold_candidates[cold_n:] + other_candidates
    rng.shuffle(reflow_pool)

    assert_no_leakage(cold_start_pool, eval_frozen, context="cold_start_vs_eval")
    assert_no_leakage(reflow_pool, eval_frozen, context="reflow_vs_eval")
    return eval_frozen, cold_start_pool, reflow_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Create frozen eval split + cold-start/reflow pools")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--cold-start-size", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing frozen eval split")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    in_path = Path(args.input) if args.input else repo_root / cfg["paths"]["canonical_all"]
    eval_path = repo_root / cfg["paths"]["eval_frozen"]
    sha_path = repo_root / cfg["paths"]["eval_frozen_sha256"]
    cold_path = repo_root / cfg["paths"]["cold_start_pool"]
    reflow_path = repo_root / cfg["paths"]["reflow_pool"]

    if eval_path.exists() and not args.force:
        raise RuntimeError(f"{eval_path} already exists! Refusing to overwrite frozen test set without --force.")

    records = read_jsonl(in_path)
    if not records:
        raise RuntimeError(f"No records found in {in_path}")

    scfg = cfg["split"]
    eval_frozen, cold_start, reflow = build_splits(
        records=records,
        seed=int(cfg["project"]["seed"]),
        eval_ratio_per_domain=float(scfg["eval_ratio_per_domain"]),
        eval_max_per_domain=int(scfg["eval_max_per_domain"]),
        eval_min_per_domain=int(scfg["eval_min_per_domain"]),
        cold_start_domains=list(scfg.get("cold_start_domains", [])),
        cold_start_size=int(args.cold_start_size or scfg["cold_start_size"]),
    )

    write_jsonl(eval_frozen, eval_path)
    digest = sha256_file(eval_path)
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    sha_path.write_text(f"{digest}  {eval_path.name}\n", encoding="utf-8")
    write_jsonl(cold_start, cold_path)
    write_jsonl(reflow, reflow_path)

    summary = {
        "total_deduped": len(eval_frozen) + len(cold_start) + len(reflow),
        "eval_frozen": len(eval_frozen),
        "eval_frozen_sha256": digest,
        "pool_cold_start": len(cold_start),
        "pool_reflow": len(reflow),
    }
    save_json(summary, repo_root / cfg["paths"]["manifests_dir"] / "split_summary.json")
    print(f"Split complete: {summary}")


if __name__ == "__main__":
    main()
