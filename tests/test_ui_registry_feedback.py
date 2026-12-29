"""Unit tests for imaging-condition stratification, model registry, rollback, and feedback queue."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.common import ImageRecord, TextRegion, sha256_file
from src.feedback.queue import FeedbackQueue
from src.ingest.imaging_conditions import analyze_imaging_conditions, stratified_round_split
from src.registry.model_registry import (
    compose_e2e_version,
    list_registry_rows,
    load_registry,
    register_det_version,
    register_rec_version,
    register_version,
    rollback_version,
    switch_active_version,
)


class TestModelRegistryAndRollback(unittest.TestCase):
    def test_register_switch_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "model_registry.json"
            active_path = Path(tmp) / "active_model.json"

            fake_onnx = Path(tmp) / "r2_int8.onnx"
            fake_onnx.write_bytes(b"onnx-bytes")
            fake_pt = Path(tmp) / "r1.pt"
            fake_pt.write_bytes(b"pt-bytes")

            register_version(
                {"version_id": "round-1", "family": "evolution", "round": 1, "yolo_model_path": str(fake_pt), "metrics": {"e2e_f1": 0.62}},
                registry_path=reg_path,
            )
            register_version(
                {"version_id": "round-2-int8", "family": "quantized_int8", "round": 2, "backend": "onnxruntime", "yolo_model_path": str(fake_onnx), "metrics": {"e2e_f1": 0.68, "latency_ms": 18.5}},
                registry_path=reg_path,
            )

            switch_active_version("round-1", reg_path, active_path)
            self.assertEqual(load_registry(reg_path)["active_version_id"], "round-1")

            switch_active_version("round-2-int8", reg_path, active_path)
            active_meta = json.loads(active_path.read_text(encoding="utf-8"))
            self.assertEqual(active_meta["model_version"], "round-2-int8")
            self.assertEqual(active_meta["backend"], "onnxruntime")

            # Rollback once -> round-1
            rolled1 = rollback_version(reg_path, active_path)
            self.assertEqual(rolled1["version_id"], "round-1")

            # Rollback again -> pretrained-v0
            rolled2 = rollback_version(reg_path, active_path)
            self.assertEqual(rolled2["version_id"], "pretrained-v0")

            with self.assertRaises(RuntimeError):
                rollback_version(reg_path, active_path)

            rows = list_registry_rows(reg_path)
            self.assertEqual(len(rows), 3)

    def test_independent_det_rec_compose_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "model_registry.json"
            active_path = Path(tmp) / "active_model.json"
            det_p = Path(tmp) / "yolo_v1.onnx"
            det_p.write_bytes(b"det")
            rec_d = Path(tmp) / "rec_v0"
            rec_d.mkdir()
            (rec_d / "inference.json").write_text("{}", encoding="utf-8")

            register_det_version({"version_id": "det-v1-onnx", "family": "onnx", "backend": "onnxruntime", "model_path": str(det_p)}, reg_path)
            register_rec_version({"version_id": "rec-v0-ft", "family": "evolution", "backend": "paddle_infer", "model_dir": str(rec_d)}, reg_path)
            e2e = compose_e2e_version("e2e-mix-1", "det-v1-onnx", "rec-v0-ft", reg_path)
            self.assertEqual(e2e["det_version_id"], "det-v1-onnx")
            self.assertEqual(e2e["rec_version_id"], "rec-v0-ft")
            switch_active_version("e2e-mix-1", reg_path, active_path)
            self.assertEqual(json.loads(active_path.read_text(encoding="utf-8"))["model_version"], "e2e-mix-1")

    def test_discover_local_models_deduplicates_job_paths(self) -> None:
        from src.registry.model_registry import discover_local_models

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            job_dir = runs_dir / "jobs" / "v1-joint-abc"
            rec_dir = job_dir / "ppocr_rec_infer"
            rec_dir.mkdir(parents=True)
            pt_file = job_dir / "yolo_best.pt"
            pt_file.write_bytes(b"pt")
            (rec_dir / "inference.json").write_text("{}", encoding="utf-8")
            reg_path = runs_dir / "model_registry.json"

            register_det_version({"version_id": "det-v1-joint-abc", "model_path": str(pt_file.resolve())}, reg_path)
            register_rec_version({"version_id": "rec-v1-joint-abc", "model_dir": str(rec_dir.resolve())}, reg_path)
            register_version(
                {
                    "version_id": "v1-joint-abc",
                    "det_version_id": "det-v1-joint-abc",
                    "rec_version_id": "rec-v1-joint-abc",
                    "yolo_model_path": str(pt_file.resolve()),
                    "ppocr_rec_model_dir": str(rec_dir.resolve()),
                },
                reg_path,
            )

            discover_local_models(runs_dir, reg_path)
            reg = load_registry(reg_path)
            det_ids = [v["version_id"] for v in reg["det_versions"]]
            rec_ids = [v["version_id"] for v in reg["rec_versions"]]
            e2e_ids = [v["version_id"] for v in reg["versions"]]
            self.assertNotIn("det-jobs-v1-joint-abc", det_ids)
            self.assertNotIn("rec-jobs-v1-joint-abc", rec_ids)
            self.assertNotIn("jobs-v1-joint-abc", e2e_ids)

    def test_build_effective_rec_config_long_text_and_width(self) -> None:
        from src.train.train_ppocr_rec import build_effective_rec_config

        tpl = Path("/home/r/Projects/labelstudio/third_party/PaddleOCR/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml")
        if not tpl.exists():
            self.skipTest("PaddleOCR config template missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = build_effective_rec_config(
                config_template=tpl,
                crops_dir=root / "crops",
                train_label_txt=root / "train.txt",
                eval_label_txt=root / "val.txt",
                save_model_dir=root / "ckpt",
                save_infer_dir=root / "infer",
                epochs=5,
                batch_size=8,
                use_gpu=False,
                max_text_length=80,
                rec_width=640,
            )
            self.assertEqual(cfg["Global"]["max_text_length"], 80)
            self.assertEqual(cfg["Global"]["d2s_train_image_shape"], [3, 48, 640])
            self.assertEqual(cfg["Train"]["sampler"]["scales"], [[640, 32], [640, 48], [640, 64]])
            head_nrtr = [h["NRTRHead"] for h in cfg["Architecture"]["Head"]["head_list"] if "NRTRHead" in h][0]
            self.assertEqual(head_nrtr["max_text_length"], 80)
            eval_resize = [t["RecResizeImg"] for t in cfg["Eval"]["dataset"]["transforms"] if "RecResizeImg" in t][0]
            self.assertEqual(eval_resize["image_shape"], [3, 48, 640])


class TestFeedbackQueue(unittest.TestCase):
    def test_enqueue_updates_stats_and_creates_ls_task(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "sample.jpg"
            Image.new("RGB", (200, 100), (120, 140, 160)).save(img)

            q = FeedbackQueue(root / "feedback_queue")
            reg = TextRegion("r0", [[10, 10], [100, 10], [100, 40], [10, 40]], "CAFE", "horizontal", False, 0.8, 0.4, "pred")

            q.enqueue(img, model_version="round-1", verdict="正确", push_to_ls=False)
            bad = q.enqueue(
                img,
                model_version="round-1",
                verdict="有误",
                error_types=["text_error", "box_shift"],
                corrected_text="#1: COFFEE",
                note="lowlight blur",
                regions=[reg],
                push_to_ls=False,
            )

            stats = q.get_stats()
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["correct_count"], 1)
            self.assertEqual(stats["incorrect_count"], 1)
            self.assertEqual(stats["pending_count"], 1)
            self.assertEqual(stats["error_type_counts"]["text_error"], 1)
            self.assertEqual(stats["error_type_counts"]["box_shift"], 1)

            task_file = Path(bad["ls_task_path"])
            self.assertTrue(task_file.exists())
            task_json = json.loads(task_file.read_text(encoding="utf-8"))
            self.assertEqual(task_json["data"]["corrected_text"], "#1: COFFEE")
            self.assertEqual(len(task_json["predictions"][0]["result"]), 2)


class TestImagingStratification(unittest.TestCase):
    def test_imaging_buckets_and_balanced_rounds(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recs: list[ImageRecord] = []
            for i in range(24):
                luma = 30 if i % 3 == 0 else (120 if i % 3 == 1 else 220)
                img = Image.new("RGB", (200, 120), (luma, luma, luma))
                d = ImageDraw.Draw(img)
                # Ensure unique content hash per test image
                d.rectangle([2, 2, 12 + i * 6, 18], fill=((luma + i * 17) % 256, (i * 31) % 256, (i * 53) % 256))
                if i % 2 == 0:
                    for x in range(10, 190, 12):
                        d.line([(x, 10), (x, 110)], fill=(255 - luma, 255 - luma, 255 - luma), width=2)
                p = root / "data" / "raw" / f"img_{i:03d}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                img.save(p)
                label = "curved" if i % 4 == 0 else "horizontal"
                pts = [[10, 10], [60, 5], [110, 10], [110, 40], [60, 35], [10, 40]] if label == "curved" else [[10, 10], [110, 10], [110, 40], [10, 40]]
                recs.append(
                    ImageRecord(
                        image_id=f"img_{i:03d}",
                        image_path=f"data/raw/img_{i:03d}.jpg",
                        width=200,
                        height=120,
                        sha256=sha256_file(p),
                        domain="total_text",
                        original_split="train",
                        regions=[TextRegion(f"r_{i}", pts, "TEST", label, False, source="gt")],
                    )
                )

            annotated, summary = analyze_imaging_conditions(recs, root)
            self.assertIn("lowlight", summary["brightness"])
            self.assertIn("bright", summary["brightness"])
            self.assertIn("curved", summary["geometry"])

            eval_s, cold_s, reflow_s, report = stratified_round_split(
                annotated, eval_size=6, cold_start_size=4, round_sizes=[4, 4, 4], seed=42
            )
            self.assertEqual(len(eval_s), 6)
            self.assertEqual(len(cold_s), 4)
            self.assertEqual(len(reflow_s), 14)
            self.assertGreaterEqual(len(report["cold_start_strata"]), 3)
            self.assertGreaterEqual(len(report["suggested_round_strata"]["round_1"]), 3)


if __name__ == "__main__":
    unittest.main()
