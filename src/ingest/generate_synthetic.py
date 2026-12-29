"""Generate a tiny synthetic signboard dataset for offline smoke-testing ONLY.

Do not report synthetic smoke-test accuracy as a real benchmark result; replace
with real public datasets (CTW1500 / Total-Text / ICDAR2015 / RCTW-17 / ArT)
for formal experiments.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from src.common import (
    ImageRecord,
    TextRegion,
    clamp_points,
    classify_region_geometry,
    load_yaml,
    sha256_file,
    to_posix_rel,
    write_jsonl,
)

SAMPLE_TEXTS_CLEAN = [
    "咖啡馆",
    "便利店",
    "药房",
    "书店",
    "bakery",
    "EXIT",
    "OPEN",
    "CAFE",
    "停车场",
    "银行",
]

SAMPLE_TEXTS_HARD = [
    "老字号牛肉面",
    "24H自助洗衣",
    "东门入口处",
    "WELCOME",
    "EXPRESS",
    "五金建材部",
    "南湖路128号",
    "NO PARKING",
]


def _pick_font(size: int):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_sample(
    rng: random.Random,
    out_path: Path,
    domain: str,
    texts: list[str],
    width: int = 640,
    height: int = 480,
    allow_rotation: bool = False,
    add_noise: bool = False,
) -> list[TextRegion]:
    from PIL import Image, ImageDraw, ImageFilter

    bg = (rng.randint(30, 210), rng.randint(30, 210), rng.randint(30, 210))
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Background stripes mimicking street/shop facades
    for _ in range(rng.randint(2, 5)):
        x1 = rng.randint(0, width - 40)
        y1 = rng.randint(0, height - 40)
        x2 = rng.randint(x1 + 20, width)
        y2 = rng.randint(y1 + 20, height)
        col = tuple(max(0, min(255, c + rng.randint(-35, 35))) for c in bg)
        draw.rectangle([x1, y1, x2, y2], fill=col)

    n_boxes = rng.randint(1, 3)
    regions: list[TextRegion] = []
    font = _pick_font(size=rng.randint(22, 34))

    for idx in range(n_boxes):
        text = rng.choice(texts)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = max(bbox[2] - bbox[0] + 16, 40)
        th = max(bbox[3] - bbox[1] + 12, 24)
        patch = Image.new("RGBA", (tw, th), (rng.randint(200, 255), rng.randint(200, 255), rng.randint(200, 255), 255))
        pdraw = ImageDraw.Draw(patch)
        text_col = (rng.randint(0, 60), rng.randint(0, 60), rng.randint(0, 60), 255)
        pdraw.text((8, 4), text, fill=text_col, font=font)

        angle = rng.uniform(-22, 22) if allow_rotation else rng.uniform(-2, 2)
        rotated = patch.rotate(angle, expand=True, resample=Image.BICUBIC)
        rw, rh = rotated.size
        cx = rng.randint(rw // 2 + 10, max(rw // 2 + 11, width - rw // 2 - 10))
        cy = rng.randint(rh // 2 + 10, max(rh // 2 + 11, height - rh // 2 - 10))
        img.paste(rotated, (cx - rw // 2, cy - rh // 2), rotated)

        rad = math.radians(-angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        corners_local = [(-tw / 2, -th / 2), (tw / 2, -th / 2), (tw / 2, th / 2), (-tw / 2, th / 2)]
        pts = [[cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a] for lx, ly in corners_local]
        pts = clamp_points(pts, width, height)
        label = classify_region_geometry(pts, ignore=False)
        regions.append(
            TextRegion(
                id=f"{domain}_{out_path.stem}_r{idx:03d}",
                points=pts,
                text=text,
                label=label,
                ignore=False,
                source="gt",
            )
        )

    if add_noise and rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.2)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=90)
    return regions


def generate_synthetic_dataset(
    repo_root: Path,
    n_clean: int = 40,
    n_hard: int = 40,
    seed: int = 42,
) -> list[ImageRecord]:
    rng = random.Random(seed)
    records: list[ImageRecord] = []

    for domain, count, texts, rot, noise in [
        ("synthetic_clean", n_clean, SAMPLE_TEXTS_CLEAN, False, False),
        ("synthetic_hard", n_hard, SAMPLE_TEXTS_HARD, True, True),
    ]:
        for i in range(count):
            img_path = repo_root / "data" / "raw" / domain / f"{domain}_{i:04d}.jpg"
            regions = _render_sample(
                rng=rng,
                out_path=img_path,
                domain=domain,
                texts=texts,
                allow_rotation=rot,
                add_noise=noise,
            )
            records.append(
                ImageRecord(
                    image_id=f"{domain}_{i:04d}",
                    image_path=to_posix_rel(img_path, repo_root),
                    width=640,
                    height=480,
                    sha256=sha256_file(img_path),
                    domain=domain,
                    original_split="synthetic",
                    regions=regions,
                    meta={"synthetic": True},
                )
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tiny synthetic smoke-test signboard dataset")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--n-clean", type=int, default=40)
    parser.add_argument("--n-hard", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    recs = generate_synthetic_dataset(repo_root, args.n_clean, args.n_hard, args.seed)
    out = repo_root / cfg["paths"]["canonical_all"]
    count = write_jsonl(recs, out)
    print(f"Generated {count} synthetic smoke-test records -> {out}")


if __name__ == "__main__":
    main()
