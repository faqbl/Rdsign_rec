"""Reproducible PaddleOCR PP-OCRv5_mobile_rec fine-tuning & export wrapper.

Writes a fully materialized YAML config (`effective_rec_config.yml`) into `run_dir`
instead of relying on fragile `-o key=val` CLI overrides.
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from src.common import load_yaml, save_json


def build_effective_rec_config(
    config_template: Path,
    crops_dir: Path,
    train_label_txt: Path,
    eval_label_txt: Path | None,
    save_model_dir: Path,
    save_infer_dir: Path,
    epochs: int,
    batch_size: int,
    use_gpu: bool,
    pretrained_model: str = "",
    character_dict_path: str = "",
    max_text_length: int = 38,
    rec_width: int = 320,
) -> dict[str, Any]:
    cfg = copy.deepcopy(load_yaml(config_template))
    width = max(320, int(rec_width))
    g = cfg.setdefault("Global", {})
    g["use_gpu"] = bool(use_gpu)
    g["distributed"] = False
    g["epoch_num"] = int(epochs)
    g["save_model_dir"] = save_model_dir.resolve().as_posix()
    g["save_inference_dir"] = save_infer_dir.resolve().as_posix()
    g["save_epoch_step"] = max(1, int(epochs) // 3)
    g["eval_batch_step"] = [0, 150]
    g["max_text_length"] = int(max_text_length)
    g["d2s_train_image_shape"] = [3, 48, width]
    g["cal_metric_during_train"] = True
    g["print_batch_step"] = 5

    if pretrained_model:
        pm = pretrained_model.strip()
        if pm.endswith(".pdparams"):
            pm = pm[:-9]
        pm_path = Path(pm)
        if not pm_path.is_absolute():
            pm_path = Path.cwd() / pm_path
        g["pretrained_model"] = pm_path.resolve().as_posix()
    else:
        g["pretrained_model"] = None

    if character_dict_path:
        g["character_dict_path"] = character_dict_path

    # Match NRTR max_text_length inside head and RecConAug if present
    head_list = cfg.get("Architecture", {}).get("Head", {}).get("head_list", [])
    for h in head_list:
        if isinstance(h, dict) and "NRTRHead" in h:
            h["NRTRHead"]["max_text_length"] = int(max_text_length)

    opt = cfg.setdefault("Optimizer", {})
    if isinstance(opt.get("lr"), dict):
        opt["lr"]["warmup_epoch"] = 1

    train_cfg = cfg.setdefault("Train", {})
    tds = train_cfg.setdefault("dataset", {})
    tds["data_dir"] = crops_dir.resolve().as_posix()
    tds["label_file_list"] = [train_label_txt.resolve().as_posix()]
    for tf in tds.get("transforms", []):
        if isinstance(tf, dict) and "RecConAug" in tf:
            tf["RecConAug"]["max_text_length"] = int(max_text_length)
            tf["RecConAug"]["image_shape"] = [48, width, 3]

    if "sampler" in train_cfg and isinstance(train_cfg["sampler"], dict):
        train_cfg["sampler"]["first_bs"] = int(batch_size)
        train_cfg["sampler"]["scales"] = [[width, 32], [width, 48], [width, 64]]
    tloader = train_cfg.setdefault("loader", {})
    tloader["batch_size_per_card"] = int(batch_size)
    tloader["drop_last"] = False
    tloader["num_workers"] = 2

    eval_cfg = cfg.setdefault("Eval", {})
    eds = eval_cfg.setdefault("dataset", {})
    eds["data_dir"] = crops_dir.resolve().as_posix()
    eds["label_file_list"] = [(eval_label_txt or train_label_txt).resolve().as_posix()]
    for tf in eds.get("transforms", []):
        if isinstance(tf, dict) and "RecResizeImg" in tf:
            tf["RecResizeImg"]["image_shape"] = [3, 48, width]
    eloader = eval_cfg.setdefault("loader", {})
    eloader["batch_size_per_card"] = int(batch_size)
    eloader["drop_last"] = False
    eloader["num_workers"] = 2

    return cfg


def _write_yaml(data: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return path


def run_ppocr_rec_training(
    paddleocr_repo_dir: Path,
    config_template: Path,
    crops_dir: Path,
    train_label_txt: Path,
    eval_label_txt: Path | None,
    run_dir: Path,
    epochs: int,
    batch_size: int,
    use_gpu: bool,
    pretrained_model: str = "",
    character_dict_path: str = "",
    max_text_length: int = 38,
    rec_width: int = 320,
) -> Path:
    train_script = paddleocr_repo_dir / "tools" / "train.py"
    export_script = paddleocr_repo_dir / "tools" / "export_model.py"
    if not train_script.exists():
        raise FileNotFoundError(
            f"PaddleOCR training repo not found at {paddleocr_repo_dir}. "
            "Clone https://github.com/PaddlePaddle/PaddleOCR into third_party/PaddleOCR."
        )

    save_model_dir = run_dir / "ppocr_rec_ckpt"
    save_infer_dir = run_dir / "ppocr_rec_infer"
    effective_cfg = build_effective_rec_config(
        config_template=config_template,
        crops_dir=crops_dir,
        train_label_txt=train_label_txt,
        eval_label_txt=eval_label_txt,
        save_model_dir=save_model_dir,
        save_infer_dir=save_infer_dir,
        epochs=epochs,
        batch_size=batch_size,
        use_gpu=use_gpu,
        pretrained_model=pretrained_model,
        character_dict_path=character_dict_path,
        max_text_length=max_text_length,
        rec_width=rec_width,
    )
    train_yaml = _write_yaml(effective_cfg, run_dir / "effective_rec_config.yml")

    subprocess.run([sys.executable, str(train_script), "-c", str(train_yaml.resolve())], cwd=str(paddleocr_repo_dir), check=True)

    # Export best_accuracy if evaluated, else latest checkpoint
    export_cfg = copy.deepcopy(effective_cfg)
    best_ckpt = save_model_dir / "best_accuracy"
    if not (save_model_dir / "best_accuracy.pdparams").exists():
        best_ckpt = save_model_dir / "latest"
    export_cfg["Global"]["pretrained_model"] = best_ckpt.resolve().as_posix()
    export_cfg["Global"]["save_inference_dir"] = save_infer_dir.resolve().as_posix()
    export_yaml = _write_yaml(export_cfg, run_dir / "effective_rec_export_config.yml")

    subprocess.run([sys.executable, str(export_script), "-c", str(export_yaml.resolve())], cwd=str(paddleocr_repo_dir), check=True)
    save_json({"effective_config": str(train_yaml), "export_config": str(export_yaml), "inference_dir": str(save_infer_dir)}, run_dir / "ppocr_rec_meta.json")
    return save_infer_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune and export PP-OCRv5_mobile_rec")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--train-label-txt", required=True)
    parser.add_argument("--eval-label-txt", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    repo_root = Path(cfg["project"]["repo_root"]).resolve()
    rcfg = cfg["models"]["ppocr_rec"]
    infer_dir = run_ppocr_rec_training(
        paddleocr_repo_dir=repo_root / rcfg["paddleocr_repo_dir"],
        config_template=repo_root / rcfg["config_template"],
        crops_dir=repo_root / cfg["paths"]["crops_dir"],
        train_label_txt=Path(args.train_label_txt),
        eval_label_txt=Path(args.eval_label_txt) if args.eval_label_txt else None,
        run_dir=Path(args.run_dir),
        epochs=int(args.epochs if args.epochs is not None else rcfg["epochs"]),
        batch_size=int(args.batch_size if args.batch_size is not None else rcfg["batch_size"]),
        use_gpu=False if args.cpu else bool(rcfg.get("use_gpu", True)),
        pretrained_model=args.pretrained if args.pretrained is not None else str(rcfg.get("pretrained_model", "")),
        character_dict_path=str(rcfg.get("character_dict_path", "")),
        max_text_length=int(rcfg.get("max_text_length", 38)),
        rec_width=int(rcfg.get("rec_width", 320)),
    )
    print(f"PP-OCRv5_mobile_rec inference model exported -> {infer_dir}")


if __name__ == "__main__":
    main()
