"""Imaging-condition analyzer and stratified multi-round sampler."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.common import ImageRecord, assert_no_leakage, load_yaml, read_jsonl, save_json, sha256_file, write_jsonl


def _compute_image_metrics_pil(image_path: Path) -> dict[str, float]:
    """Compute brightness, contrast, and sharpness variance using Pillow (zero OpenCV req)."""
    from PIL import Image, ImageFilter

    with Image.open(image_path) as img:
        gray = img.convert("L")
        gray.thumbnail((320, 320))
        pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
        n = max(len(pixels), 1)
        mean = sum(pixels) / n
        var = sum((p - mean) ** 2 for p in pixels) / n
        std = math.sqrt(var)

        # Edge-energy Laplacian proxy for blur/sharpness
        lap_kernel = ImageFilter.Kernel(
            size=(3, 3),
            kernel=[0, 1, 0, 1, -4, 1, 0, 1, 0],
            scale=1,
            offset=128,
        )
        lap_img = gray.filter(lap_kernel)
        lap = list(lap_img.get_flattened_data() if hasattr(lap_img, "get_flattened_data") else lap_img.getdata())
        lap_mean = sum(lap) / max(len(lap), 1)
        lap_var = sum((p - lap_mean) ** 2 for p in lap) / max(len(lap), 1)

        return {
            "brightness": round(mean, 2),
            "contrast": round(std, 2),
            "sharpness": round(lap_var, 2),
            "aspect_ratio": round(img.width / max(img.height, 1), 3),
        }


def analyze_imaging_conditions(records: list[ImageRecord], repo_root: Path) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Annotate each ImageRecord.meta with objective imaging conditions and stratum bucket."""
    metrics_list: list[dict[str, float]] = []
    for rec in records:
        p = repo_root / rec.image_path
        m = _compute_image_metrics_pil(p)
        metrics_list.append(m)

    # Adaptive sharpness threshold (bottom 30% treated as relatively soft/blurry)
    sharp_vals = sorted(m["sharpness"] for m in metrics_list)
    blur_thr = sharp_vals[int(len(sharp_vals) * 0.30)] if sharp_vals else 100.0

    brightness_counts: Counter[str] = Counter()
    sharpness_counts: Counter[str] = Counter()
    contrast_counts: Counter[str] = Counter()
    geometry_counts: Counter[str] = Counter()
    stratum_counts: Counter[str] = Counter()

    for rec, m in zip(records, metrics_list):
        if m["brightness"] < 85.0:
            bright_tag = "lowlight"
        elif m["brightness"] > 170.0:
            bright_tag = "bright"
        else:
            bright_tag = "normal_light"

        sharp_tag = "blur" if m["sharpness"] <= blur_thr else "sharp"
        contrast_tag = "low_contrast" if m["contrast"] < 45.0 else "high_contrast"

        labels = {r.label for r in rec.regions if not r.ignore}
        if "curved" in labels:
            geom_tag = "curved"
        elif "vertical" in labels:
            geom_tag = "vertical"
        else:
            geom_tag = "horizontal"

        stratum = f"{bright_tag}__{sharp_tag}__{geom_tag}"
        rec.meta["imaging"] = {
            **m,
            "brightness_bucket": bright_tag,
            "sharpness_bucket": sharp_tag,
            "contrast_bucket": contrast_tag,
            "geometry_bucket": geom_tag,
        }
        rec.meta["stratum"] = stratum

        brightness_counts[bright_tag] += 1
        sharpness_counts[sharp_tag] += 1
        contrast_counts[contrast_tag] += 1
        geometry_counts[geom_tag] += 1
        stratum_counts[stratum] += 1

    summary = {
        "total_images": len(records),
        "blur_sharpness_threshold": round(blur_thr, 2),
        "brightness": dict(brightness_counts),
        "sharpness": dict(sharpness_counts),
        "contrast": dict(contrast_counts),
        "geometry": dict(geometry_counts),
        "strata": dict(stratum_counts.most_common()),
    }
    return records, summary


def stratified_round_split(
    records: list[ImageRecord],
    eval_size: int = 80,
    cold_start_size: int = 60,
    round_sizes: list[int] | None = None,
    seed: int = 42,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord], dict[str, Any]]:
    """Assign records across (eval_frozen, cold_start, reflow_pool) while covering every stratum.

    Uses round-robin dealing over shuffled per-stratum queues so every split and every
    round slice receives balanced coverage across brightness, blur, and text geometry.
    """
    r_sizes = round_sizes or [60, 60, 60]
    rng = random.Random(seed)
    from src.ingest.convert import deduplicate_records

    deduped, _ = deduplicate_records(records)
    by_stratum: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in deduped:
        stratum = str(rec.meta.get("stratum", "unknown"))
        by_stratum[stratum].append(rec)

    for items in by_stratum.values():
        rng.shuffle(items)

    # Interleave strata largest-first with round-robin so rare conditions appear early
    ordered_strata = sorted(by_stratum.keys(), key=lambda s: len(by_stratum[s]), reverse=True)
    interleaved: list[ImageRecord] = []
    idx = 0
    while True:
        added = False
        for s in ordered_strata:
            bucket = by_stratum[s]
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1

    eval_n = min(eval_size, max(1, len(interleaved) // 4))
    eval_frozen = interleaved[:eval_n]
    rem = interleaved[eval_n:]

    cold_n = min(cold_start_size, max(1, len(rem) // 4))
    cold_start = rem[:cold_n]
    reflow_pool = rem[cold_n:]

    # Tag suggested balanced round assignment inside meta for transparency
    cursor = 0
    round_coverage: dict[str, dict[str, int]] = {}
    for r_idx, r_sz in enumerate(r_sizes, start=1):
        sl = reflow_pool[cursor : cursor + r_sz]
        cursor += len(sl)
        c: Counter[str] = Counter()
        for rec in sl:
            rec.meta["suggested_round"] = r_idx
            c[str(rec.meta.get("stratum", "unknown"))] += 1
        round_coverage[f"round_{r_idx}"] = dict(c)

    assert_no_leakage(cold_start, eval_frozen, context="stratified_cold_vs_eval")
    assert_no_leakage(reflow_pool, eval_frozen, context="stratified_reflow_vs_eval")

    def _cnt(items: list[ImageRecord]) -> dict[str, int]:
        return dict(Counter(str(x.meta.get("stratum", "unknown")) for x in items))

    report = {
        "eval_frozen_count": len(eval_frozen),
        "cold_start_count": len(cold_start),
        "reflow_pool_count": len(reflow_pool),
        "eval_strata": _cnt(eval_frozen),
        "cold_start_strata": _cnt(cold_start),
        "suggested_round_strata": round_coverage,
    }
    return eval_frozen, cold_start, reflow_pool, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze imaging conditions and build stratified closed-loop splits")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--eval-size", type=int, default=120)
    parser.add_argument("--cold-start-size", type=int, default=80)
    parser.add_argument("--round-sizes", nargs="+", type=int, default=[80, 80, 80])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    in_path = Path(args.input) if args.input else repo_root / cfg["paths"]["canonical_all"]
    eval_path = repo_root / cfg["paths"]["eval_frozen"]
    sha_path = repo_root / cfg["paths"]["eval_frozen_sha256"]
    cold_path = repo_root / cfg["paths"]["cold_start_pool"]
    reflow_path = repo_root / cfg["paths"]["reflow_pool"]

    if eval_path.exists() and not args.force:
        raise RuntimeError(f"{eval_path} already exists! Pass --force to rebuild.")

    recs = read_jsonl(in_path)
    if not recs:
        raise RuntimeError(f"No records found in {in_path}")

    recs, imaging_summary = analyze_imaging_conditions(recs, repo_root)
    write_jsonl(recs, in_path)

    eval_frozen, cold_start, reflow_pool, split_report = stratified_round_split(
        recs,
        eval_size=args.eval_size,
        cold_start_size=args.cold_start_size,
        round_sizes=args.round_sizes,
        seed=int(cfg["project"]["seed"]),
    )

    write_jsonl(eval_frozen, eval_path)
    digest = sha256_file(eval_path)
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    sha_path.write_text(f"{digest}  {eval_path.name}\n", encoding="utf-8")
    write_jsonl(cold_start, cold_path)
    write_jsonl(reflow_pool, reflow_path)

    save_json(
        {"imaging": imaging_summary, "split": split_report, "eval_frozen_sha256": digest},
        repo_root / cfg["paths"]["manifests_dir"] / "imaging_split_report.json",
    )
    print(f"Stratified split complete: eval={len(eval_frozen)}, cold={len(cold_start)}, reflow={len(reflow_pool)}, strata={len(imaging_summary['strata'])}")


if __name__ == "__main__":
    main()
