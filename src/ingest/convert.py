"""Ingestion adapters converting public scene-text datasets to canonical JSONL."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from src.common import (
    ImageRecord,
    TextRegion,
    clamp_points,
    classify_region_geometry,
    dir_size_gb,
    get_image_size,
    load_yaml,
    sha256_file,
    to_posix_rel,
    write_jsonl,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_image_for_stem(image_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        cand = image_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
        cand_upper = image_dir / f"{stem}{ext.upper()}"
        if cand_upper.exists():
            return cand_upper
    return None


def _is_ignore_text(text: str, ignore_token: str = "###") -> bool:
    t = (text or "").strip()
    return t == "" or t == ignore_token or t == "*" or t.lower() == "dontcare"


def parse_icdar_like(
    image_dir: Path,
    gt_dir: Path,
    domain: str,
    repo_root: Path,
    split: str = "train",
    has_difficulty_col: bool = False,
    limit: int | None = None,
    ignore_token: str = "###",
) -> list[ImageRecord]:
    """Parse ICDAR-2015 / RCTW-17 style `gt_<stem>.txt` or `<stem>.txt` files.

    Line formats supported:
    - ICDAR15: `x1,y1,x2,y2,x3,y3,x4,y4,transcription`
    - RCTW-17: `x1,y1,x2,y2,x3,y3,x4,y4,difficulty,"transcription"`
    """
    records: list[ImageRecord] = []
    gt_files = sorted(gt_dir.glob("*.txt"))
    for gt_file in gt_files:
        if limit is not None and len(records) >= limit:
            break
        stem = gt_file.stem
        if stem.startswith("gt_"):
            stem = stem[3:]
        img_path = _find_image_for_stem(image_dir, stem)
        if img_path is None:
            continue
        width, height = get_image_size(img_path)
        regions: list[TextRegion] = []
        with open(gt_file, "r", encoding="utf-8-sig", errors="replace") as f:
            for idx, raw_line in enumerate(f):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 9:
                    continue
                try:
                    coords = [float(p) for p in parts[:8]]
                except ValueError:
                    continue
                if has_difficulty_col and len(parts) >= 10:
                    difficulty = parts[8].strip()
                    text = ",".join(parts[9:]).strip().strip('"')
                    ignore = difficulty == "1" or _is_ignore_text(text, ignore_token)
                else:
                    text = ",".join(parts[8:]).strip().strip('"')
                    ignore = _is_ignore_text(text, ignore_token)
                pts = [[coords[0], coords[1]], [coords[2], coords[3]], [coords[4], coords[5]], [coords[6], coords[7]]]
                pts = clamp_points(pts, width, height)
                label = classify_region_geometry(pts, ignore=ignore)
                regions.append(
                    TextRegion(
                        id=f"{domain}_{stem}_r{idx:03d}",
                        points=pts,
                        text=ignore_token if ignore else text,
                        label=label,
                        ignore=ignore,
                        source="gt",
                    )
                )
        records.append(
            ImageRecord(
                image_id=f"{domain}_{stem}",
                image_path=to_posix_rel(img_path, repo_root),
                width=width,
                height=height,
                sha256=sha256_file(img_path),
                domain=domain,
                original_split=split,
                regions=regions,
            )
        )
    return records


def parse_ctw1500_xml(
    image_dir: Path,
    xml_dir: Path,
    domain: str,
    repo_root: Path,
    split: str = "train",
    limit: int | None = None,
    ignore_token: str = "###",
) -> list[ImageRecord]:
    """Parse SCUT-CTW1500 XML annotations (14-point curved polygons + text)."""
    records: list[ImageRecord] = []
    for xml_file in sorted(xml_dir.glob("*.xml")):
        if limit is not None and len(records) >= limit:
            break
        stem = xml_file.stem
        img_path = _find_image_for_stem(image_dir, stem)
        if img_path is None:
            continue
        width, height = get_image_size(img_path)
        tree = ET.parse(xml_file)
        root = tree.getroot()
        regions: list[TextRegion] = []
        for idx, box in enumerate(root.iter("box")):
            left = float(box.attrib.get("left", 0))
            top = float(box.attrib.get("top", 0))
            label_el = box.find("label")
            text = (label_el.text or "").strip() if label_el is not None else ""
            ignore = _is_ignore_text(text, ignore_token)
            segs_el = box.find("segs")
            pts: list[list[float]] = []
            if segs_el is not None and segs_el.text:
                vals = [float(v) for v in segs_el.text.strip().split(",") if v.strip() != ""]
                for i in range(0, len(vals) - 1, 2):
                    pts.append([vals[i], vals[i + 1]])
            else:
                w = float(box.attrib.get("width", 0))
                h = float(box.attrib.get("height", 0))
                pts = [[left, top], [left + w, top], [left + w, top + h], [left, top + h]]
            pts = clamp_points(pts, width, height)
            region_label = classify_region_geometry(pts, ignore=ignore)
            regions.append(
                TextRegion(
                    id=f"{domain}_{stem}_r{idx:03d}",
                    points=pts,
                    text=ignore_token if ignore else text,
                    label=region_label,
                    ignore=ignore,
                    source="gt",
                )
            )
        records.append(
            ImageRecord(
                image_id=f"{domain}_{stem}",
                image_path=to_posix_rel(img_path, repo_root),
                width=width,
                height=height,
                sha256=sha256_file(img_path),
                domain=domain,
                original_split=split,
                regions=regions,
            )
        )
    return records


def parse_paddle_det_txt(
    image_root: Path,
    label_txt: Path,
    domain: str,
    repo_root: Path,
    split: str = "train",
    limit: int | None = None,
    ignore_token: str = "###",
) -> list[ImageRecord]:
    """Parse PaddleOCR det format: `<rel_img_path>\\t[{"transcription": ..., "points": ...}]`."""
    records: list[ImageRecord] = []
    with open(label_txt, "r", encoding="utf-8") as f:
        for line_idx, raw_line in enumerate(f):
            if limit is not None and len(records) >= limit:
                break
            line = raw_line.strip()
            if not line or "\t" not in line:
                continue
            rel_img, json_str = line.split("\t", 1)
            img_path = image_root / rel_img
            if not img_path.exists():
                continue
            width, height = get_image_size(img_path)
            anns = json.loads(json_str)
            stem = Path(rel_img).stem
            regions: list[TextRegion] = []
            for idx, ann in enumerate(anns):
                raw_tr = ann.get("transcription", "")
                if isinstance(raw_tr, (int, float)) or raw_tr is None:
                    # Detection-only datasets like PaddleOCR's ctw1500.zip use integer 0 as placeholder
                    text = ""
                    ignore = bool(ann.get("difficult", False))
                else:
                    text = str(raw_tr).strip()
                    ignore = bool(ann.get("difficult", False)) or _is_ignore_text(text, ignore_token)
                pts = clamp_points(ann.get("points", []), width, height)
                if len(pts) < 3:
                    continue
                region_label = classify_region_geometry(pts, ignore=ignore)
                regions.append(
                    TextRegion(
                        id=f"{domain}_{stem}_{line_idx}_r{idx:03d}",
                        points=pts,
                        text=ignore_token if ignore else text,
                        label=region_label,
                        ignore=ignore,
                        source="gt",
                    )
                )
            records.append(
                ImageRecord(
                    image_id=f"{domain}_{stem}_{line_idx}",
                    image_path=to_posix_rel(img_path, repo_root),
                    width=width,
                    height=height,
                    sha256=sha256_file(img_path),
                    domain=domain,
                    original_split=split,
                    regions=regions,
                )
            )
    return records


def parse_svt_xml(
    root_dir: Path,
    xml_path: Path,
    domain: str,
    repo_root: Path,
    split: str = "train",
    limit: int | None = None,
    ignore_token: str = "###",
) -> list[ImageRecord]:
    """Parse Street View Text (SVT) `train.xml` / `test.xml` annotations."""
    records: list[ImageRecord] = []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for img_el in root.findall("image"):
        if limit is not None and len(records) >= limit:
            break
        rel_name = (img_el.findtext("imageName") or "").strip()
        if not rel_name:
            continue
        img_path = root_dir / rel_name
        if not img_path.exists():
            continue
        width, height = get_image_size(img_path)
        stem = img_path.stem
        regions: list[TextRegion] = []
        tags_el = img_el.find("taggedRectangles")
        if tags_el is not None:
            for idx, rect in enumerate(tags_el.findall("taggedRectangle")):
                x = float(rect.attrib.get("x", 0))
                y = float(rect.attrib.get("y", 0))
                w = float(rect.attrib.get("width", 0))
                h = float(rect.attrib.get("height", 0))
                text = (rect.findtext("tag") or "").strip()
                ignore = _is_ignore_text(text, ignore_token)
                pts = clamp_points([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], width, height)
                label = classify_region_geometry(pts, ignore=ignore)
                regions.append(
                    TextRegion(
                        id=f"{domain}_{stem}_r{idx:03d}",
                        points=pts,
                        text=ignore_token if ignore else text,
                        label=label,
                        ignore=ignore,
                        source="gt",
                    )
                )
        records.append(
            ImageRecord(
                image_id=f"{domain}_{stem}",
                image_path=to_posix_rel(img_path, repo_root),
                width=width,
                height=height,
                sha256=sha256_file(img_path),
                domain=domain,
                original_split=split,
                regions=regions,
            )
        )
    return records


def deduplicate_records(records: Iterable[ImageRecord]) -> tuple[list[ImageRecord], int]:
    """Deduplicate records by SHA-256 content hash, keeping the first occurrence."""
    seen: set[str] = set()
    kept: list[ImageRecord] = []
    dropped = 0
    for rec in records:
        if rec.sha256 in seen:
            dropped += 1
            continue
        seen.add(rec.sha256)
        kept.append(rec)
    return kept, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert scene-text dataset to canonical JSONL")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--format", required=True, choices=["icdar", "rctw17", "ctw1500_xml", "paddle_det", "svt_xml"])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--images", required=True, help="Image directory (or root dir for paddle_det)")
    parser.add_argument("--labels", required=True, help="GT directory or label txt file")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="Output JSONL path (defaults to data/manifests/<domain>_<split>.jsonl)")
    parser.add_argument("--append-all", action="store_true", help="Also merge deduplicated records into canonical_all.jsonl")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    ignore_token = cfg["canonical_labels"]["ignore_token"]

    if args.format == "icdar":
        recs = parse_icdar_like(Path(args.images), Path(args.labels), args.domain, repo_root, args.split, False, args.limit, ignore_token)
    elif args.format == "rctw17":
        recs = parse_icdar_like(Path(args.images), Path(args.labels), args.domain, repo_root, args.split, True, args.limit, ignore_token)
    elif args.format == "ctw1500_xml":
        recs = parse_ctw1500_xml(Path(args.images), Path(args.labels), args.domain, repo_root, args.split, args.limit, ignore_token)
    elif args.format == "svt_xml":
        recs = parse_svt_xml(Path(args.images), Path(args.labels), args.domain, repo_root, args.split, args.limit, ignore_token)
    else:
        recs = parse_paddle_det_txt(Path(args.images), Path(args.labels), args.domain, repo_root, args.split, args.limit, ignore_token)

    recs, dup_cnt = deduplicate_records(recs)
    out_path = Path(args.out) if args.out else repo_root / cfg["paths"]["manifests_dir"] / f"{args.domain}_{args.split}.jsonl"
    written = write_jsonl(recs, out_path)

    if args.append_all:
        from src.common import read_jsonl

        all_path = repo_root / cfg["paths"]["canonical_all"]
        existing = read_jsonl(all_path)
        merged, merged_dup = deduplicate_records(existing + recs)
        write_jsonl(merged, all_path)
        print(f"Merged into {all_path}: total={len(merged)} (dropped_dups={merged_dup})")

    used_gb = dir_size_gb(repo_root / cfg["paths"]["raw_dir"])
    budget_gb = float(cfg["project"]["disk_budget_gb"])
    print(f"Ingested {written} records to {out_path} (dups_dropped={dup_cnt}). data/raw={used_gb:.2f}/{budget_gb:.1f} GB")


if __name__ == "__main__":
    main()
