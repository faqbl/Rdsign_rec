"""Shared helpers for configuration, hashing, JSONL IO, and polygon geometry."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore


Point = list[float]  # [x, y] in pixel coordinates


@dataclass
class TextRegion:
    """Canonical single text-line annotation stored in pixel coordinates."""

    id: str
    points: list[Point]
    text: str
    label: str = "horizontal"  # horizontal | vertical | curved | ignore
    ignore: bool = False
    det_score: float | None = None
    rec_score: float | None = None
    source: str = "gt"  # gt | pred | human | pseudo

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TextRegion":
        return cls(
            id=str(raw["id"]),
            points=[[float(p[0]), float(p[1])] for p in raw["points"]],
            text=str(raw.get("text", "")),
            label=str(raw.get("label", "horizontal")),
            ignore=bool(raw.get("ignore", False)),
            det_score=float(raw["det_score"]) if raw.get("det_score") is not None else None,
            rec_score=float(raw["rec_score"]) if raw.get("rec_score") is not None else None,
            source=str(raw.get("source", "gt")),
        )


@dataclass
class ImageRecord:
    """Canonical single-image manifest entry (Single Source of Truth)."""

    image_id: str
    image_path: str  # relative to repo root (POSIX slashes)
    width: int
    height: int
    sha256: str
    domain: str
    original_split: str = "unknown"
    regions: list[TextRegion] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ImageRecord":
        return cls(
            image_id=str(raw["image_id"]),
            image_path=str(raw["image_path"]),
            width=int(raw["width"]),
            height=int(raw["height"]),
            sha256=str(raw["sha256"]),
            domain=str(raw["domain"]),
            original_split=str(raw.get("original_split", "unknown")),
            regions=[TextRegion.from_dict(r) for r in raw.get("regions", [])],
            meta=dict(raw.get("meta", {})),
        )


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_yaml(path: str | Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load YAML configs: pip install PyYAML")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(records: Iterable[ImageRecord | dict[str, Any]], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            payload = rec.to_dict() if isinstance(rec, ImageRecord) else rec
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[ImageRecord]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[ImageRecord] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(ImageRecord.from_dict(json.loads(line)))
    return out


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_code_version(repo_root: str | Path = ".") -> dict[str, Any]:
    """Return lightweight git code-version metadata for triplet reproducibility."""
    import subprocess

    root = Path(repo_root).resolve()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return {
            "git_commit": commit,
            "git_branch": branch,
            "git_dirty": bool(dirty_out),
            "version_tag": f"{commit}{'-dirty' if dirty_out else ''}",
        }
    except Exception:
        return {
            "git_commit": "untracked",
            "git_branch": "",
            "git_dirty": True,
            "version_tag": "untracked",
        }


def ensure_frozen_integrity(eval_frozen_path: str | Path, sha_file_path: str | Path) -> str:
    """Verify frozen eval manifest has not been modified after Round 0 freeze."""
    actual = sha256_file(eval_frozen_path)
    sha_path = Path(sha_file_path)
    if sha_path.exists():
        expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
        if actual != expected:
            raise RuntimeError(
                f"Frozen evaluation manifest tampered! expected={expected} actual={actual}"
            )
    return actual


def assert_no_leakage(
    train_records: Sequence[ImageRecord],
    eval_records: Sequence[ImageRecord],
    context: str = "export",
) -> None:
    eval_ids = {r.image_id for r in eval_records}
    eval_hashes = {r.sha256 for r in eval_records}
    leaked_ids = [r.image_id for r in train_records if r.image_id in eval_ids]
    leaked_hashes = [r.image_id for r in train_records if r.sha256 in eval_hashes]
    if leaked_ids or leaked_hashes:
        raise RuntimeError(
            f"[{context}] Data leakage detected against eval_frozen! "
            f"ids={leaked_ids[:5]} hashes={leaked_hashes[:5]}"
        )


def normalize_text(
    text: str,
    case_sensitive: bool = False,
    strip_whitespace: bool = True,
    normalize_fullwidth: bool = True,
) -> str:
    s = text or ""
    if normalize_fullwidth:
        s = unicodedata.normalize("NFKC", s)
    if strip_whitespace:
        s = "".join(s.split())
    else:
        s = s.strip()
    if not case_sensitive:
        s = s.lower()
    return s


def order_quad_clockwise(points: Sequence[Sequence[float]]) -> list[Point]:
    """Order 4 corner points clockwise starting from top-left."""
    if len(points) != 4:
        return [[float(p[0]), float(p[1])] for p in points]
    pts = [(float(p[0]), float(p[1])) for p in points]
    pts_sorted_y = sorted(pts, key=lambda p: (p[1], p[0]))
    top = sorted(pts_sorted_y[:2], key=lambda p: p[0])
    bottom = sorted(pts_sorted_y[2:], key=lambda p: p[0], reverse=True)
    tl, tr = top[0], top[1]
    br, bl = bottom[0], bottom[1]
    return [[tl[0], tl[1]], [tr[0], tr[1]], [br[0], br[1]], [bl[0], bl[1]]]


def polygon_to_quad(points: Sequence[Sequence[float]]) -> list[Point]:
    """Compute minimum-area rotated bounding quadrilateral for any polygon."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 3:
        xs = [p[0] for p in pts] or [0.0]
        ys = [p[1] for p in pts] or [0.0]
        return [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
    try:
        import cv2
        import numpy as np

        arr = np.array(pts, dtype=np.float32)
        rect = cv2.minAreaRect(arr)
        box = cv2.boxPoints(rect)
        return order_quad_clockwise(box.tolist())
    except ImportError:
        # Pure-Python axis-aligned bbox fallback when OpenCV is unavailable
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def quad_edge_lengths(quad: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Return (width_approx, height_approx) for an ordered 4-point quad."""
    if len(quad) != 4:
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        return max(xs) - min(xs), max(ys) - min(ys)

    def dist(a: Sequence[float], b: Sequence[float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    w = 0.5 * (dist(quad[0], quad[1]) + dist(quad[2], quad[3]))
    h = 0.5 * (dist(quad[1], quad[2]) + dist(quad[3], quad[0]))
    return w, h


def classify_region_geometry(
    points: Sequence[Sequence[float]],
    ignore: bool = False,
    vertical_aspect_ratio: float = 1.5,
    curved_min_points: int = 6,
) -> str:
    if ignore:
        return "ignore"
    if len(points) >= curved_min_points:
        quad = polygon_to_quad(points)
        q_area = polygon_area(quad)
        p_area = polygon_area(points)
        # Distinguish genuine curved polygons from dense collinear rectangles
        if q_area > 0 and (p_area / q_area) < 0.88:
            return "curved"
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    if w > 0 and (h / w) >= vertical_aspect_ratio:
        return "vertical"
    if len(points) == 4:
        qw, qh = quad_edge_lengths(order_quad_clockwise(points))
        if qw > 0 and (qh / qw) >= vertical_aspect_ratio:
            return "vertical"
    return "horizontal"


def clamp_points(points: Sequence[Sequence[float]], width: int, height: int) -> list[Point]:
    out: list[Point] = []
    for p in points:
        x = max(0.0, min(float(width), float(p[0])))
        y = max(0.0, min(float(height), float(p[1])))
        out.append([round(x, 2), round(y, 2)])
    return out


def polygon_iou(poly_a: Sequence[Sequence[float]], poly_b: Sequence[Sequence[float]]) -> float:
    """Compute exact polygon IoU using Shapely, falling back to OpenCV convex or AABB."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0
    try:
        from shapely.geometry import Polygon

        pa = Polygon(poly_a)
        pb = Polygon(poly_b)
        if not pa.is_valid:
            pa = pa.buffer(0)
        if not pb.is_valid:
            pb = pb.buffer(0)
        if pa.is_empty or pb.is_empty:
            return 0.0
        inter = pa.intersection(pb).area
        union = pa.union(pb).area
        return float(inter / union) if union > 0 else 0.0
    except ImportError:
        pass

    try:
        import cv2
        import numpy as np

        aa = np.array(poly_a, dtype=np.float32)
        bb = np.array(poly_b, dtype=np.float32)
        ha = cv2.convexHull(aa)
        hb = cv2.convexHull(bb)
        inter_area, _ = cv2.intersectConvexConvex(ha, hb)
        area_a = cv2.contourArea(ha)
        area_b = cv2.contourArea(hb)
        union = area_a + area_b - inter_area
        return float(inter_area / union) if union > 0 else 0.0
    except ImportError:
        pass

    # Pure-Python axis-aligned bounding-box fallback
    ax1, ax2 = min(p[0] for p in poly_a), max(p[0] for p in poly_a)
    ay1, ay2 = min(p[1] for p in poly_a), max(p[1] for p in poly_a)
    bx1, bx2 = min(p[0] for p in poly_b), max(p[0] for p in poly_b)
    by1, by2 = min(p[1] for p in poly_b), max(p[1] for p in poly_b)
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(pred: str, gt: str) -> float:
    """Return 1 - NED in [0, 1]."""
    max_len = max(len(pred), len(gt))
    if max_len == 0:
        return 1.0
    return max(0.0, 1.0 - levenshtein_distance(pred, gt) / max_len)


def dir_size_gb(path: str | Path) -> float:
    p = Path(path)
    if not p.exists():
        return 0.0
    total = 0
    for f in p.rglob("*"):
        if f.is_file() and not f.is_symlink():
            total += f.stat().st_size
    return total / (1024**3)


def crop_quad(image: Any, points: Sequence[Sequence[float]], padding_ratio: float = 0.05, auto_rotate_vertical: bool = True, vertical_hw_ratio: float = 1.5) -> Any:
    """Perspective-crop a text region from a BGR numpy image."""
    import cv2
    import numpy as np

    quad = order_quad_clockwise(polygon_to_quad(points))
    pts = np.array(quad, dtype=np.float32)

    w_top = np.linalg.norm(pts[1] - pts[0])
    w_bot = np.linalg.norm(pts[2] - pts[3])
    h_left = np.linalg.norm(pts[3] - pts[0])
    h_right = np.linalg.norm(pts[2] - pts[1])
    dst_w = max(int(round(max(w_top, w_bot))), 8)
    dst_h = max(int(round(max(h_left, h_right))), 8)

    if padding_ratio > 0:
        center = pts.mean(axis=0, keepdims=True)
        pts = center + (pts - center) * (1.0 + padding_ratio)
        h_img, w_img = image.shape[:2]
        pts[:, 0] = np.clip(pts[:, 0], 0, max(w_img - 1, 0))
        pts[:, 1] = np.clip(pts[:, 1], 0, max(h_img - 1, 0))

    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(
        image,
        mat,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if auto_rotate_vertical and dst_h >= dst_w * vertical_hw_ratio:
        crop = np.rot90(crop, k=1)
    return crop


def rectify_curved_polygon(
    image: Any,
    points: Sequence[Sequence[float]],
    pad_ratio: float = 0.08,
) -> Any | None:
    """Flatten an even 2N-point curved polygon (N top + N bottom reversed) into a horizontal strip.

    Returns None if polygon geometry does not match valid two-rail ordering so callers
    can safely fall back to `crop_quad`.
    """
    n_pts = len(points)
    if n_pts < 8 or n_pts % 2 != 0:
        return None
    import cv2
    import numpy as np

    half = n_pts // 2
    top = np.array(points[:half], dtype=np.float32)
    bot = np.array(points[half:][::-1], dtype=np.float32)

    diff = top - bot
    norms = np.linalg.norm(diff, axis=1, keepdims=True)
    med_norm = float(np.median(norms))
    if med_norm < 2.0:
        return None

    top_exp = top + diff * pad_ratio
    bot_exp = bot - diff * pad_ratio
    h_img, w_img = image.shape[:2]
    for arr in (top_exp, bot_exp):
        arr[:, 0] = np.clip(arr[:, 0], 0, max(w_img - 1, 0))
        arr[:, 1] = np.clip(arr[:, 1], 0, max(h_img - 1, 0))

    seg_widths: list[float] = []
    seg_heights: list[float] = [float(np.linalg.norm(top_exp[i] - bot_exp[i])) for i in range(half)]
    for i in range(half - 1):
        wt = float(np.linalg.norm(top_exp[i + 1] - top_exp[i]))
        wb = float(np.linalg.norm(bot_exp[i + 1] - bot_exp[i]))
        seg_widths.append(max(4.0, 0.5 * (wt + wb)))

    total_w = sum(seg_widths)
    med_h = max(8.0, float(np.median(seg_heights)))
    if total_w < med_h * 0.4:
        return None

    target_h = int(np.clip(round(med_h), 36, 96))
    scale = target_h / med_h
    patches: list[Any] = []
    for i in range(half - 1):
        src_q = np.array([top_exp[i], top_exp[i + 1], bot_exp[i + 1], bot_exp[i]], dtype=np.float32)
        pw = max(4, int(round(seg_widths[i] * scale)))
        dst_q = np.array([[0, 0], [pw - 1, 0], [pw - 1, target_h - 1], [0, target_h - 1]], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(src_q, dst_q)
        patch = cv2.warpPerspective(
            image,
            mat,
            (pw, target_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        patches.append(patch)

    strip = np.concatenate(patches, axis=1)
    pad_x = max(6, target_h // 5)
    return cv2.copyMakeBorder(strip, 0, 0, pad_x, pad_x, cv2.BORDER_REPLICATE)


def crop_text_region(
    image: Any,
    points: Sequence[Sequence[float]],
    padding_ratio: float = 0.05,
    auto_rotate_vertical: bool = True,
    vertical_hw_ratio: float = 1.5,
    use_curved_strip: bool = True,
) -> Any:
    """Crop a text region, using piecewise rail rectification for curved 2N-point polygons."""
    if use_curved_strip and len(points) >= 8 and len(points) % 2 == 0:
        quad = polygon_to_quad(points)
        q_area = polygon_area(quad)
        p_area = polygon_area(points)
        if q_area > 0 and (p_area / q_area) < 0.90:
            rectified = rectify_curved_polygon(image, points, pad_ratio=max(0.06, padding_ratio))
            if rectified is not None:
                return rectified
    return crop_quad(
        image,
        points,
        padding_ratio=padding_ratio,
        auto_rotate_vertical=auto_rotate_vertical,
        vertical_hw_ratio=vertical_hw_ratio,
    )


def to_posix_rel(path: str | Path, root: str | Path) -> str:
    p = Path(path).resolve()
    r = Path(root).resolve()
    return p.relative_to(r).as_posix()


def get_image_size(path: str | Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as img:
        return int(img.width), int(img.height)
