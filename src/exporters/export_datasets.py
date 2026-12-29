"""Export canonical JSONL to YOLO-OBB and PaddleOCR recognition datasets."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.common import (
    ImageRecord,
    assert_no_leakage,
    crop_text_region,
    ensure_frozen_integrity,
    load_yaml,
    order_quad_clockwise,
    polygon_to_quad,
    read_jsonl,
    save_json,
    sha256_file,
)


def _symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def export_yolo_obb(
    records: list[ImageRecord],
    repo_root: Path,
    out_dir: Path,
    split_name: str = "train",
    single_class: bool = True,
    class_names: list[str] | None = None,
) -> dict[str, int]:
    """Write Ultralytics YOLO-OBB dataset (normalized 8-coord boxes + dataset.yaml)."""
    names = class_names or (["text"] if single_class else ["horizontal", "vertical", "curved"])
    name_to_id = {n: i for i, n in enumerate(names)}

    img_out = out_dir / "images" / split_name
    lbl_out = out_dir / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    box_count = 0
    for rec in records:
        src_img = repo_root / rec.image_path
        ext = src_img.suffix or ".jpg"
        dst_img = img_out / f"{rec.image_id}{ext}"
        _symlink_or_copy(src_img, dst_img)

        lines: list[str] = []
        w = max(rec.width, 1)
        h = max(rec.height, 1)
        for region in rec.regions:
            if region.ignore:
                continue
            cls_id = 0 if single_class else name_to_id.get(region.label, 0)
            quad = order_quad_clockwise(polygon_to_quad(region.points))
            coords: list[str] = []
            for x, y in quad:
                xn = max(0.0, min(1.0, x / w))
                yn = max(0.0, min(1.0, y / h))
                coords.append(f"{xn:.6f} {yn:.6f}")
            lines.append(f"{cls_id} " + " ".join(coords))
            box_count += 1

        (lbl_out / f"{rec.image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # Write dataset.yaml pointing val to val/ if present, else train/ (eval uses frozen manifest!)
    val_dir = "images/val" if (out_dir / "images" / "val").exists() else f"images/{split_name}"
    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(names)])
    yaml_text = f"path: {out_dir.resolve().as_posix()}\ntrain: images/train\nval: {val_dir}\nnames:\n{names_block}\n"
    (out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    return {"images": len(records), "boxes": box_count}


def export_ppocr_rec(
    records: list[ImageRecord],
    repo_root: Path,
    crops_dir: Path,
    label_txt_path: Path,
    padding_ratio: float = 0.05,
    auto_rotate_vertical: bool = True,
    vertical_hw_ratio: float = 1.5,
) -> dict[str, int]:
    """Crop polygons into text-line images and emit PaddleOCR `rel_path\\ttext` label file."""
    import cv2

    crops_dir.mkdir(parents=True, exist_ok=True)
    label_txt_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    skipped = 0
    for rec in records:
        src_img = repo_root / rec.image_path
        image = cv2.imread(str(src_img))
        if image is None:
            skipped += 1
            continue
        for idx, region in enumerate(rec.regions):
            text = (region.text or "").replace("\t", " ").replace("\n", " ").strip()
            if region.ignore or not text:
                skipped += 1
                continue
            crop = crop_text_region(
                image,
                region.points,
                padding_ratio=padding_ratio,
                auto_rotate_vertical=auto_rotate_vertical,
                vertical_hw_ratio=vertical_hw_ratio,
                use_curved_strip=True,
            )
            crop_name = f"{rec.image_id}_r{idx:03d}.jpg"
            crop_path = crops_dir / crop_name
            if not crop_path.exists():
                cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines.append(f"{crop_name}\t{text}")

    label_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"crops": len(lines), "skipped": skipped}


def export_round_bundle(
    train_manifest_path: Path,
    eval_frozen_path: Path,
    eval_sha_path: Path,
    repo_root: Path,
    export_dir: Path,
    crops_dir: Path,
    cfg: dict,
    skip_crops: bool = False,
) -> dict:
    """Export both YOLO-OBB and PP-OCRv5 Rec training views with strict leakage checks."""
    frozen_sha = ensure_frozen_integrity(eval_frozen_path, eval_sha_path)
    eval_records = read_jsonl(eval_frozen_path)
    train_records = read_jsonl(train_manifest_path)
    assert_no_leakage(train_records, eval_records, context=f"export:{export_dir.name}")

    label_cfg = cfg["canonical_labels"]
    infer_cfg = cfg["inference"]

    yolo_stats = export_yolo_obb(
        records=train_records,
        repo_root=repo_root,
        out_dir=export_dir / "yolo_obb",
        split_name="train",
        single_class=bool(label_cfg.get("yolo_single_class", True)),
        class_names=list(label_cfg.get("yolo_class_names", ["text"])),
    )

    # Also export a tiny val split view pointing to eval_frozen? NO! Never expose eval_frozen
    # to training early-stopping selection directly if you want an unbiased frozen test set;
    # keep YOLO val pointed at train by default (or pass a dedicated val manifest when available).
    rec_stats = {"crops": 0, "skipped": 0}
    if not skip_crops:
        rec_stats = export_ppocr_rec(
            records=train_records,
            repo_root=repo_root,
            crops_dir=crops_dir,
            label_txt_path=export_dir / "ppocr_rec" / "train_gt.txt",
            padding_ratio=float(infer_cfg.get("crop_padding_ratio", 0.05)),
            auto_rotate_vertical=bool(infer_cfg.get("auto_rotate_vertical", True)),
            vertical_hw_ratio=float(infer_cfg.get("vertical_hw_ratio", 1.5)),
        )

    domain_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for rec in train_records:
        domain_counts[rec.domain] = domain_counts.get(rec.domain, 0) + 1
        for r in rec.regions:
            label_counts[r.label] = label_counts.get(r.label, 0) + 1

    meta = {
        "train_manifest": str(train_manifest_path),
        "train_manifest_sha256": sha256_file(train_manifest_path),
        "eval_frozen_sha256": frozen_sha,
        "yolo_obb": yolo_stats,
        "ppocr_rec": rec_stats,
        "domain_counts": domain_counts,
        "label_counts": label_counts,
    }
    save_json(meta, export_dir / "manifest.json")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export canonical manifest to YOLO-OBB + PP-OCRv5 Rec formats")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--skip-crops", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    meta = export_round_bundle(
        train_manifest_path=Path(args.train_manifest),
        eval_frozen_path=repo_root / cfg["paths"]["eval_frozen"],
        eval_sha_path=repo_root / cfg["paths"]["eval_frozen_sha256"],
        repo_root=repo_root,
        export_dir=Path(args.out_dir),
        crops_dir=repo_root / cfg["paths"]["crops_dir"],
        cfg=cfg,
        skip_crops=args.skip_crops,
    )
    print(f"Export complete: {meta}")


if __name__ == "__main__":
    main()
