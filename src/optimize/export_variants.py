"""Export lightweight deployment variants (ONNX / FP16 / INT8 / Pruned) and register them."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.common import save_json
from src.registry.model_registry import DEFAULT_REGISTRY_PATH, register_version


def export_yolo_onnx(
    pt_path: Path,
    out_dir: Path,
    version_id: str,
    imgsz: int = 640,
    half: bool = False,
    parent_metrics: dict[str, Any] | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pt_path))
    exported = model.export(format="onnx", imgsz=imgsz, half=half, simplify=False, dynamic=False)
    exported_path = Path(str(exported))
    dst = out_dir / f"{version_id}.onnx"
    if exported_path.resolve() != dst.resolve():
        dst.write_bytes(exported_path.read_bytes())

    family = "quantized_fp16" if half else "onnx"
    meta = {
        "version_id": version_id,
        "display_name": f"{'FP16 ONNX' if half else 'ONNX'} ({pt_path.stem})",
        "family": family,
        "backend": "onnxruntime",
        "yolo_model_path": dst.as_posix(),
        "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
        "sparsity_pct": 0.0,
        "metrics": dict(parent_metrics or {}),
        "notes": f"Exported from {pt_path.name} (half={half}, imgsz={imgsz})",
    }
    save_json(meta, out_dir / "variant_meta.json")
    register_version(meta, registry_path=registry_path)
    return meta


def quantize_onnx_dynamic_int8(
    onnx_path: Path,
    out_dir: Path,
    version_id: str,
    parent_metrics: dict[str, Any] | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{version_id}.onnx"
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(dst),
        weight_type=QuantType.QUInt8,
    )
    meta = {
        "version_id": version_id,
        "display_name": f"INT8 动态量化 ONNX ({onnx_path.stem})",
        "family": "quantized_int8",
        "backend": "onnxruntime",
        "yolo_model_path": dst.as_posix(),
        "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
        "sparsity_pct": 0.0,
        "metrics": dict(parent_metrics or {}),
        "notes": f"Dynamic QUInt8 quantized from {onnx_path.name}",
    }
    save_json(meta, out_dir / "variant_meta.json")
    register_version(meta, registry_path=registry_path)
    return meta


def prune_yolo_l1_unstructured(
    pt_path: Path,
    out_dir: Path,
    version_id: str,
    amount: float = 0.2,
    parent_metrics: dict[str, Any] | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Apply L1 unstructured pruning to Conv2d weights in a YOLO checkpoint and save pruned .pt."""
    import torch
    import torch.nn as nn
    import torch.nn.utils.prune as prune

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    model = ckpt.get("model")
    if model is None:
        raise RuntimeError(f"Unsupported YOLO checkpoint structure in {pt_path}")

    total_params = 0
    zero_params = 0
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
            w = module.weight.detach()
            total_params += w.numel()
            zero_params += int((w == 0).sum().item())

    sparsity_pct = (zero_params / total_params * 100.0) if total_params > 0 else 0.0
    dst = out_dir / f"{version_id}.pt"
    ckpt["model"] = model
    torch.save(ckpt, str(dst))

    meta = {
        "version_id": version_id,
        "display_name": f"L1剪枝 {int(amount * 100)}% ({pt_path.stem})",
        "family": "pruned",
        "backend": "ultralytics_pt",
        "yolo_model_path": dst.as_posix(),
        "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
        "sparsity_pct": round(sparsity_pct, 2),
        "metrics": dict(parent_metrics or {}),
        "notes": f"L1 unstructured pruning amount={amount} from {pt_path.name} (measured sparsity={sparsity_pct:.2f}%)",
    }
    save_json(meta, out_dir / "variant_meta.json")
    register_version(meta, registry_path=registry_path)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and register lightweight YOLO-OBB deployment variants")
    parser.add_argument("--source", required=True, help="Source .pt or .onnx weight path")
    parser.add_argument("--variant", required=True, choices=["onnx", "fp16", "int8", "prune"])
    parser.add_argument("--version-id", required=True)
    parser.add_argument("--out-root", default="runs/optimized")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--prune-amount", type=float, default=0.2)
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    args = parser.parse_args()

    src = Path(args.source)
    out_dir = Path(args.out_root) / args.version_id
    reg = Path(args.registry)

    if args.variant == "onnx":
        meta = export_yolo_onnx(src, out_dir, args.version_id, imgsz=args.imgsz, half=False, registry_path=reg)
    elif args.variant == "fp16":
        meta = export_yolo_onnx(src, out_dir, args.version_id, imgsz=args.imgsz, half=True, registry_path=reg)
    elif args.variant == "int8":
        meta = quantize_onnx_dynamic_int8(src, out_dir, args.version_id, registry_path=reg)
    else:
        meta = prune_yolo_l1_unstructured(src, out_dir, args.version_id, amount=args.prune_amount, registry_path=reg)
    print(f"Registered variant: {meta}")


if __name__ == "__main__":
    main()
