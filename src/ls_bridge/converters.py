"""Convert between canonical ImageRecord/TextRegion and Label Studio JSON formats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common import (
    ImageRecord,
    TextRegion,
    clamp_points,
    classify_region_geometry,
    normalized_edit_similarity,
    polygon_iou,
)


def regions_to_ls_results(
    regions: list[TextRegion],
    image_width: int,
    image_height: int,
    from_name_poly: str = "tag",
    from_name_text: str = "transcription",
    to_name: str = "image",
) -> list[dict[str, Any]]:
    """Build Label Studio prediction result list with paired PolygonLabels + TextArea."""
    results: list[dict[str, Any]] = []
    if image_width <= 0 or image_height <= 0:
        return results

    for idx, region in enumerate(regions):
        rid = region.id or f"r_{idx:04d}"
        points_pct = [
            [
                round(max(0.0, min(100.0, (x / image_width) * 100.0)), 3),
                round(max(0.0, min(100.0, (y / image_height) * 100.0)), 3),
            ]
            for x, y in region.points
        ]
        poly_entry: dict[str, Any] = {
            "id": rid,
            "from_name": from_name_poly,
            "to_name": to_name,
            "type": "polygonlabels",
            "original_width": image_width,
            "original_height": image_height,
            "value": {
                "points": points_pct,
                "polygonlabels": [region.label],
            },
        }
        if region.det_score is not None:
            poly_entry["score"] = round(float(region.det_score), 4)
        results.append(poly_entry)

        text_entry: dict[str, Any] = {
            "id": rid,
            "from_name": from_name_text,
            "to_name": to_name,
            "type": "textarea",
            "original_width": image_width,
            "original_height": image_height,
            "value": {
                "text": [region.text],
            },
        }
        if region.rec_score is not None:
            text_entry["score"] = round(float(region.rec_score), 4)
        results.append(text_entry)

    return results


def ls_results_to_regions(
    results: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    source: str = "human",
    ignore_token: str = "###",
) -> list[TextRegion]:
    """Parse Label Studio annotation/prediction results back into canonical TextRegions."""
    polys: dict[str, dict[str, Any]] = {}
    texts: dict[str, str] = {}

    for item in results:
        rid = str(item.get("id", ""))
        rtype = item.get("type")
        value = item.get("value", {})
        if rtype == "polygonlabels":
            polys[rid] = item
        elif rtype == "textarea":
            tlist = value.get("text", [])
            texts[rid] = str(tlist[0]).strip() if tlist else ""

    regions: list[TextRegion] = []
    for rid, pitem in polys.items():
        val = pitem.get("value", {})
        w = int(pitem.get("original_width") or image_width)
        h = int(pitem.get("original_height") or image_height)
        pts_pct = val.get("points", [])
        pts_px = [[(p[0] / 100.0) * w, (p[1] / 100.0) * h] for p in pts_pct]
        pts_px = clamp_points(pts_px, w, h)
        if len(pts_px) < 3:
            continue
        labels = val.get("polygonlabels", [])
        label = str(labels[0]) if labels else ""
        text = texts.get(rid, "")
        ignore = label == "ignore" or text == ignore_token
        if not label:
            label = classify_region_geometry(pts_px, ignore=ignore)
        regions.append(
            TextRegion(
                id=rid,
                points=pts_px,
                text=ignore_token if ignore else text,
                label="ignore" if ignore else label,
                ignore=ignore,
                det_score=float(pitem["score"]) if pitem.get("score") is not None else None,
                source=source,
            )
        )
    return regions


def make_ls_task_payload(
    record: ImageRecord,
    model_version: str = "init",
    local_files_prefix: str = "/data/local-files/?d=",
    predicted_regions: list[TextRegion] | None = None,
    prediction_score: float | None = None,
    uncertainty_score: float | None = None,
    review_bucket: str = "human_review",
) -> dict[str, Any]:
    """Create a Label Studio importable task JSON payload with optional pre-annotations."""
    # Map repo-relative `data/raw/...` to container `/label-studio/files/raw/...`
    rel = record.image_path.replace("\\", "/")
    if rel.startswith("data/"):
        ls_rel = rel[len("data/") :]
    else:
        ls_rel = rel
    payload: dict[str, Any] = {
        "data": {
            "image": f"{local_files_prefix}{ls_rel}",
            "image_id": record.image_id,
            "domain": record.domain,
            "sha256": record.sha256,
            "review_bucket": review_bucket,
            "uncertainty": round(float(uncertainty_score), 4) if uncertainty_score is not None else None,
        }
    }
    regs = predicted_regions if predicted_regions is not None else record.regions
    if regs:
        payload["predictions"] = [
            {
                "model_version": model_version,
                "score": round(float(prediction_score), 4) if prediction_score is not None else 0.5,
                "result": regions_to_ls_results(regs, record.width, record.height),
            }
        ]
    return payload


def compute_correction_effort(
    pred_regions: list[TextRegion],
    accepted_regions: list[TextRegion],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Quantify labeling effort required to turn pre-annotations into accepted truth."""
    valid_acc = [r for r in accepted_regions if not r.ignore]
    valid_pred = [r for r in pred_regions if not r.ignore]

    if not valid_acc and not valid_pred:
        return {"mean_box_iou": 1.0, "box_change_rate": 0.0, "text_edit_rate": 0.0, "added_or_removed": 0.0}

    used_pred: set[int] = set()
    ious: list[float] = []
    edit_rates: list[float] = []
    matched = 0

    for acc in valid_acc:
        best_iou = 0.0
        best_j = -1
        for j, pred in enumerate(valid_pred):
            if j in used_pred:
                continue
            iou = polygon_iou(acc.points, pred.points)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            used_pred.add(best_j)
            matched += 1
            ious.append(best_iou)
            sim = normalized_edit_similarity(valid_pred[best_j].text, acc.text)
            edit_rates.append(1.0 - sim)
        else:
            ious.append(0.0)
            edit_rates.append(1.0)

    unmatched_pred = len(valid_pred) - len(used_pred)
    denom = max(len(valid_acc), 1)
    return {
        "mean_box_iou": round(sum(ious) / denom, 4),
        "box_change_rate": round(1.0 - matched / denom, 4),
        "text_edit_rate": round(sum(edit_rates) / denom, 4),
        "added_or_removed": float((len(valid_acc) - matched) + unmatched_pred),
    }


def write_ls_import_json(tasks: list[dict[str, Any]], out_path: str | Path) -> Path:
    import json

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)
    return p
