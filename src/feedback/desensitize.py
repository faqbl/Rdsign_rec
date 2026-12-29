"""Lightweight PII desensitization helpers for text feedback and dataset exports."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from src.common import ImageRecord

# Patterns intentionally conservative to avoid corrupting normal street-sign text/prices/years.
_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("cn_id_card", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[ID_REDACTED]"),
    ("cn_mobile", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[PHONE_REDACTED]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    ("bank_card", re.compile(r"(?<!\d)\d{16,19}(?!\d)"), "[CARD_REDACTED]"),
)


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Mask obvious PII patterns in free text and return (sanitized_text, hit_counts)."""
    if not text:
        return "", {}
    hits: dict[str, int] = {}
    out = text
    for name, pat, repl in _PATTERNS:
        out, n = pat.subn(repl, out)
        if n > 0:
            hits[name] = hits.get(name, 0) + n
    return out, hits


def audit_records_pii(records: Sequence[ImageRecord], apply_redaction: bool = False) -> dict[str, Any]:
    """Scan (and optionally redact in place) text regions for PII patterns."""
    total_hits: dict[str, int] = {}
    affected_images = 0
    affected_regions = 0
    for rec in records:
        img_hit = False
        for reg in rec.regions:
            if not reg.text:
                continue
            sanitized, hits = redact_text(reg.text)
            if hits:
                img_hit = True
                affected_regions += 1
                for k, v in hits.items():
                    total_hits[k] = total_hits.get(k, 0) + v
                if apply_redaction:
                    reg.text = sanitized
        if img_hit:
            affected_images += 1
    return {
        "policy": "regex_pii_v1 (cn_id_card, cn_mobile, email, bank_card)",
        "redaction_applied": bool(apply_redaction),
        "scanned_images": len(records),
        "affected_images": affected_images,
        "affected_regions": affected_regions,
        "hit_counts": total_hits,
    }


def blur_boxes_on_image(
    src_path: str | Path,
    dst_path: str | Path,
    boxes_xyxy: Sequence[tuple[int, int, int, int]],
    ksize: int = 31,
) -> dict[str, Any]:
    """Optional image-level privacy hook: Gaussian-blur specified face/plate boxes."""
    import cv2

    img = cv2.imread(str(src_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image for blur: {src_path}")
    h, w = img.shape[:2]
    k = max(3, int(ksize) | 1)
    applied = 0
    for x1, y1, x2, y2 in boxes_xyxy:
        xa, xb = max(0, min(w, int(x1))), max(0, min(w, int(x2)))
        ya, yb = max(0, min(h, int(y1))), max(0, min(h, int(y2)))
        if xb - xa < 2 or yb - ya < 2:
            continue
        roi = img[ya:yb, xa:xb]
        img[ya:yb, xa:xb] = cv2.GaussianBlur(roi, (k, k), 0)
        applied += 1
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), img)
    return {"boxes_blurred": applied, "dst_path": Path(dst_path).as_posix()}
