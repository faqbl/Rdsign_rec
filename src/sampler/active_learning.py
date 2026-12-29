"""Active learning sampler for YOLO-OBB + PP-OCRv5 end-to-end closed loop."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.common import ImageRecord, TextRegion, polygon_to_quad, quad_edge_lengths


@dataclass
class ScoredCandidate:
    record: ImageRecord
    pred_regions: list[TextRegion]
    uncertainty: float
    det_uncertainty: float
    rec_uncertainty: float
    geometry_difficulty: float
    empty_or_anomaly: float
    is_pseudo_candidate: bool
    phash: int | None = None


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def compute_average_hash(image_path: str | Path) -> int | None:
    """Compute a 64-bit grayscale average hash for lightweight diversity deduplication."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            small = img.convert("L").resize((8, 8))
            pixels = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
        mean_val = sum(pixels) / len(pixels)
        bits = 0
        for i, px in enumerate(pixels):
            if px >= mean_val:
                bits |= 1 << i
        return bits
    except Exception:
        return None


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_edge_density(image_path: str | Path) -> float:
    """Cheap proxy to spot dense text scenes where YOLO-OBB returned zero boxes."""
    try:
        import cv2

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.5
        resized = cv2.resize(img, (256, 256))
        edges = cv2.Canny(resized, 100, 200)
        return float((edges > 0).mean())
    except Exception:
        return 0.5


def score_prediction(
    record: ImageRecord,
    pred_regions: list[TextRegion],
    al_cfg: dict[str, Any],
    image_abs_path: str | Path | None = None,
    round_idx: int = 1,
) -> ScoredCandidate:
    """Compute end-to-end joint uncertainty U(x) in [0, 1] from YOLO-OBB + PP-OCRv5 outputs."""
    w = al_cfg.get("weights", {})
    sc = al_cfg.get("scoring", {})
    pl = al_cfg.get("pseudo_labeling", {})

    w_det = float(w.get("det_uncertainty", 0.35))
    w_rec = float(w.get("rec_uncertainty", 0.40))
    w_geo = float(w.get("geometry_difficulty", 0.15))
    w_emp = float(w.get("empty_or_anomaly", 0.10))

    active_regs = [r for r in pred_regions if not r.ignore]
    if not active_regs:
        edge_proxy = compute_edge_density(image_abs_path) if image_abs_path else float(sc.get("zero_box_base_score", 0.55))
        empty_score = min(1.0, max(0.35, edge_proxy * 3.0))
        total = min(1.0, w_det * 0.75 + w_rec * 0.50 + w_geo * 0.20 + w_emp * empty_score)
        return ScoredCandidate(
            record=record,
            pred_regions=[],
            uncertainty=round(total, 4),
            det_uncertainty=0.75,
            rec_uncertainty=0.50,
            geometry_difficulty=0.20,
            empty_or_anomaly=round(empty_score, 4),
            is_pseudo_candidate=False,
        )

    det_confs = [r.det_score if r.det_score is not None else 0.5 for r in active_regs]
    rec_confs = [r.rec_score if r.rec_score is not None else 0.5 for r in active_regs]

    u_det = max(0.0, min(1.0, 1.0 - _percentile(det_confs, 0.25)))
    u_rec = max(0.0, min(1.0, 1.0 - _percentile(rec_confs, 0.25)))

    extreme_ar = float(sc.get("extreme_aspect_ratio", 6.0))
    hard_geom_count = 0
    empty_text_count = 0
    for r in active_regs:
        if r.label in ("vertical", "curved"):
            hard_geom_count += 1
        else:
            qw, qh = quad_edge_lengths(polygon_to_quad(r.points))
            ar = max(qw / max(qh, 1.0), qh / max(qw, 1.0))
            if ar >= extreme_ar:
                hard_geom_count += 1
        if not (r.text or "").strip():
            empty_text_count += 1

    u_geo = min(1.0, hard_geom_count / len(active_regs))
    u_emp = min(1.0, empty_text_count / len(active_regs))

    total = w_det * u_det + w_rec * u_rec + w_geo * u_geo + w_emp * u_emp
    total = max(0.0, min(1.0, total))

    pseudo_ok = (
        bool(pl.get("enabled", False))
        and round_idx >= int(pl.get("min_round", 2))
        and min(det_confs) >= float(pl.get("min_det_conf", 0.85))
        and min(rec_confs) >= float(pl.get("min_rec_conf", 0.95))
        and empty_text_count == 0
    )
    return ScoredCandidate(
        record=record,
        pred_regions=pred_regions,
        uncertainty=round(total, 4),
        det_uncertainty=round(u_det, 4),
        rec_uncertainty=round(u_rec, 4),
        geometry_difficulty=round(u_geo, 4),
        empty_or_anomaly=round(u_emp, 4),
        is_pseudo_candidate=pseudo_ok,
    )


def select_batch(
    candidates: list[ScoredCandidate],
    budget: int,
    strategy: str,
    al_cfg: dict[str, Any],
    seed: int = 42,
    repo_root: Path | None = None,
) -> tuple[list[ScoredCandidate], list[ScoredCandidate]]:
    """Select (human_review_batch, pseudo_label_batch) from scored unlabeled candidates."""
    if budget <= 0 or not candidates:
        return [], []

    if strategy == "random":
        rng = random.Random(seed)
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        return shuffled[:budget], []

    pl_cfg = al_cfg.get("pseudo_labeling", {})
    div_cfg = al_cfg.get("diversity", {})
    use_div = bool(div_cfg.get("enabled", True))
    ham_thr = int(div_cfg.get("phash_hamming_threshold", 6))

    pseudo_max = int(round(budget * float(pl_cfg.get("max_ratio_of_round_budget", 0.2)))) if pl_cfg.get("enabled") else 0
    pseudo_pool = [c for c in candidates if c.is_pseudo_candidate]
    pseudo_pool.sort(key=lambda c: c.uncertainty)
    pseudo_selected = pseudo_pool[:pseudo_max]
    pseudo_ids = {c.record.image_id for c in pseudo_selected}

    human_target = max(0, budget - len(pseudo_selected))
    ranked = sorted([c for c in candidates if c.record.image_id not in pseudo_ids], key=lambda c: c.uncertainty, reverse=True)

    selected: list[ScoredCandidate] = []
    deferred: list[ScoredCandidate] = []
    seen_hashes: list[int] = []

    for cand in ranked:
        if len(selected) >= human_target:
            break
        if use_div and repo_root is not None:
            ph = compute_average_hash(repo_root / cand.record.image_path)
            cand.phash = ph
            if ph is not None and any(hamming_distance(ph, h) <= ham_thr for h in seen_hashes):
                deferred.append(cand)
                continue
            if ph is not None:
                seen_hashes.append(ph)
        selected.append(cand)

    # Top up if diversity filter left fewer items than human_target
    if len(selected) < human_target:
        for cand in deferred:
            if len(selected) >= human_target:
                break
            selected.append(cand)

    return selected, pseudo_selected
