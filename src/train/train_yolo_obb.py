"""Reproducible Ultralytics YOLO-OBB trainer for the scene-text flywheel."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.common import load_yaml, save_json, set_global_seed


def train_yolo_obb(
    dataset_yaml: Path,
    run_dir: Path,
    base_weights: str,
    imgsz: int = 640,
    epochs: int = 30,
    batch: int = 8,
    lr0: float = 0.002,
    workers: int = 2,
    device: str = "0",
    patience: int = 10,
    amp: bool = True,
    seed: int = 42,
) -> Path:
    from ultralytics import YOLO

    set_global_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(base_weights)
    model.train(
        data=str(dataset_yaml.resolve()),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        lr0=lr0,
        workers=workers,
        device=device,
        patience=patience,
        amp=amp,
        seed=seed,
        deterministic=True,
        project=str(run_dir.resolve()),
        name="yolo_obb",
        exist_ok=True,
        save_period=-1,
        plots=False,
    )
    best_pt = run_dir / "yolo_obb" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "yolo_obb" / "weights" / "last.pt"
    stable_dst = run_dir / "yolo_best.pt"
    shutil.copy2(best_pt, stable_dst)
    save_json(
        {
            "dataset_yaml": str(dataset_yaml),
            "base_weights": base_weights,
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "seed": seed,
            "best_weights": str(stable_dst),
        },
        run_dir / "yolo_train_meta.json",
    )
    return stable_dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO-OBB text detector")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--dataset-yaml", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    ycfg = cfg["models"]["yolo"]
    best = train_yolo_obb(
        dataset_yaml=Path(args.dataset_yaml),
        run_dir=Path(args.run_dir),
        base_weights=args.weights or ycfg["base_weights"],
        imgsz=int(ycfg["imgsz"]),
        epochs=int(args.epochs if args.epochs is not None else ycfg["epochs"]),
        batch=int(args.batch if args.batch is not None else ycfg["batch"]),
        lr0=float(ycfg["lr0"]),
        workers=int(ycfg["workers"]),
        device=str(args.device if args.device is not None else ycfg["device"]),
        patience=int(ycfg["patience"]),
        amp=bool(ycfg.get("amp", True)),
        seed=int(cfg["project"]["seed"]),
    )
    print(f"YOLO-OBB best weights saved -> {best}")


if __name__ == "__main__":
    main()
