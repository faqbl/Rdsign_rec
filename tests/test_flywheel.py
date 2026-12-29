"""Unit and end-to-end dry-run tests for the Scheme B scene-text flywheel."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.common import (
    ImageRecord,
    TextRegion,
    assert_no_leakage,
    classify_region_geometry,
    load_yaml,
    normalized_edit_similarity,
    order_quad_clockwise,
    polygon_iou,
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from src.eval.evaluator import evaluate_predictions
from src.exporters.export_datasets import export_round_bundle
from src.ingest.convert import deduplicate_records, parse_icdar_like, parse_paddle_det_txt
from src.ingest.freeze_split import build_splits
from src.ls_bridge.converters import (
    compute_correction_effort,
    ls_results_to_regions,
    make_ls_task_payload,
    regions_to_ls_results,
)
from src.pipeline.loop import run_experiment
from src.sampler.active_learning import score_prediction, select_batch


def _make_sample_record(img_id: str, domain: str, sha: str, text: str = "咖啡馆", rel_path: str | None = None) -> ImageRecord:
    return ImageRecord(
        image_id=img_id,
        image_path=rel_path or f"data/raw/{domain}/{img_id}.jpg",
        width=640,
        height=480,
        sha256=sha,
        domain=domain,
        original_split="train",
        regions=[
            TextRegion(
                id=f"{img_id}_r0",
                points=[[100.0, 100.0], [300.0, 100.0], [300.0, 160.0], [100.0, 160.0]],
                text=text,
                label="horizontal",
                ignore=False,
                source="gt",
            ),
            TextRegion(
                id=f"{img_id}_r1",
                points=[[400.0, 50.0], [450.0, 50.0], [450.0, 300.0], [400.0, 300.0]],
                text="竖排",
                label="vertical",
                ignore=False,
                source="gt",
            ),
            TextRegion(
                id=f"{img_id}_r2",
                points=[[10.0, 10.0], [50.0, 10.0], [50.0, 30.0], [10.0, 30.0]],
                text="###",
                label="ignore",
                ignore=True,
                source="gt",
            ),
        ],
    )


class TestGeometryAndMetrics(unittest.TestCase):
    def test_order_quad_and_classify(self) -> None:
        pts = [[300, 160], [100, 100], [100, 160], [300, 100]]
        ordered = order_quad_clockwise(pts)
        self.assertEqual(ordered[0], [100.0, 100.0])
        self.assertEqual(ordered[2], [300.0, 160.0])
        self.assertEqual(classify_region_geometry(ordered), "horizontal")
        vert = [[10, 10], [50, 10], [50, 200], [10, 200]]
        self.assertEqual(classify_region_geometry(vert), "vertical")

    def test_iou_and_ned(self) -> None:
        box = [[0, 0], [100, 0], [100, 50], [0, 50]]
        shifted = [[50, 0], [150, 0], [150, 50], [50, 50]]
        self.assertAlmostEqual(polygon_iou(box, box), 1.0, places=3)
        self.assertAlmostEqual(polygon_iou(box, shifted), 1.0 / 3.0, places=2)
        self.assertAlmostEqual(normalized_edit_similarity("牛肉面", "牛肉粉"), 2.0 / 3.0, places=4)

    def test_evaluator_ignores_dontcare_fp(self) -> None:
        gt = [_make_sample_record("i1", "d1", "aaa")]
        preds = {
            "i1": [
                TextRegion("p0", [[100, 100], [300, 100], [300, 160], [100, 160]], "咖啡馆", "horizontal", False, 0.9, 0.95, "pred"),
                TextRegion("p1", [[400, 50], [450, 50], [450, 300], [400, 300]], "竖", "vertical", False, 0.9, 0.7, "pred"),
                # Overlaps the ignore GT region; must NOT be penalized as FP
                TextRegion("p2", [[10, 10], [50, 10], [50, 30], [10, 30]], "noise", "horizontal", False, 0.6, 0.5, "pred"),
            ]
        }
        m = evaluate_predictions(gt, preds, iou_threshold=0.5)
        self.assertEqual(m["overall"]["det_precision"], 1.0)
        self.assertEqual(m["overall"]["det_recall"], 1.0)
        self.assertEqual(m["overall"]["det_hmean"], 1.0)
        self.assertAlmostEqual(m["overall"]["rec_exact_acc"], 0.5, places=4)
        self.assertAlmostEqual(m["overall"]["e2e_f1"], 0.5, places=4)


class TestLabelStudioRoundTrip(unittest.TestCase):
    def test_ls_polygon_textarea_roundtrip_and_effort(self) -> None:
        rec = _make_sample_record("img_001", "ctw1500", "sha1")
        results = regions_to_ls_results(rec.regions, rec.width, rec.height)
        self.assertEqual(len(results), 6)  # 3 regions * (polygon + textarea)
        poly_ids = {x["id"] for x in results if x["type"] == "polygonlabels"}
        text_ids = {x["id"] for x in results if x["type"] == "textarea"}
        self.assertEqual(poly_ids, text_ids)

        parsed = ls_results_to_regions(results, rec.width, rec.height, source="human")
        self.assertEqual(len(parsed), 3)
        effort = compute_correction_effort(parsed, rec.regions)
        self.assertEqual(effort["box_change_rate"], 0.0)
        self.assertEqual(effort["text_edit_rate"], 0.0)

        task = make_ls_task_payload(rec, model_version="r1", uncertainty_score=0.73)
        self.assertTrue(task["data"]["image"].startswith("/data/local-files/?d="))
        self.assertEqual(task["predictions"][0]["model_version"], "r1")


class TestLeakageAndClosedLoop(unittest.TestCase):
    def test_dedup_and_leakage_guard(self) -> None:
        r1 = _make_sample_record("a", "d1", "same_hash")
        r2 = _make_sample_record("b", "d1", "same_hash")
        r3 = _make_sample_record("c", "d2", "other_hash")
        deduped, dropped = deduplicate_records([r1, r2, r3])
        self.assertEqual(len(deduped), 2)
        self.assertEqual(dropped, 1)
        with self.assertRaises(RuntimeError):
            assert_no_leakage([r1], [r2], context="unit")

    def test_active_learning_prioritizes_low_conf_and_vertical(self) -> None:
        al_cfg = load_yaml("configs/active_learning.yaml")
        easy = _make_sample_record("easy", "d1", "h1")
        hard = _make_sample_record("hard", "d2", "h2")
        c_easy = score_prediction(
            easy,
            [TextRegion("e0", [[10, 10], [100, 10], [100, 40], [10, 40]], "OPEN", "horizontal", False, 0.98, 0.99, "pred")],
            al_cfg,
            round_idx=2,
        )
        c_hard = score_prediction(
            hard,
            [TextRegion("h0", [[10, 10], [40, 10], [40, 150], [10, 150]], "", "vertical", False, 0.35, 0.25, "pred")],
            al_cfg,
            round_idx=2,
        )
        self.assertGreater(c_hard.uncertainty, c_easy.uncertainty)
        human, _pseudo = select_batch([c_easy, c_hard], budget=1, strategy="active", al_cfg=al_cfg)
        self.assertEqual(human[0].record.image_id, "hard")

    def test_three_round_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create tiny placeholder image files (1x1 valid PNG bytes not even needed with empty Pillow-free size helper)
            all_recs: list[ImageRecord] = []
            for dom, prefix, n in [("rctw17", "r", 24), ("ctw1500", "c", 24)]:
                dom_dir = root / "data" / "raw" / dom
                dom_dir.mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    img_p = dom_dir / f"{prefix}_{i:03d}.jpg"
                    img_p.write_bytes(f"fake-image-{dom}-{i}".encode())
                    all_recs.append(
                        _make_sample_record(
                            img_id=f"{dom}_{i:03d}",
                            domain=dom,
                            sha=sha256_file(img_p),
                            rel_path=f"data/raw/{dom}/{img_p.name}",
                        )
                    )

            eval_recs, cold, reflow = build_splits(
                all_recs,
                seed=42,
                eval_ratio_per_domain=0.25,
                eval_max_per_domain=10,
                eval_min_per_domain=4,
                cold_start_domains=["rctw17"],
                cold_start_size=8,
            )
            manifests = root / "data" / "manifests"
            manifests.mkdir(parents=True, exist_ok=True)
            write_jsonl(eval_recs, manifests / "eval_frozen.jsonl")
            (manifests / "eval_frozen.sha256").write_text(
                sha256_file(manifests / "eval_frozen.jsonl") + "  eval_frozen.jsonl\n",
                encoding="utf-8",
            )
            write_jsonl(cold, manifests / "pool_cold_start.jsonl")
            write_jsonl(reflow, manifests / "pool_reflow.jsonl")

            cfg = load_yaml("configs/project.yaml")
            cfg["project"]["repo_root"] = str(root)
            cfg["split"]["round_budgets"] = [8, 8, 8]
            al_cfg = load_yaml("configs/active_learning.yaml")

            active_rows = run_experiment(cfg, al_cfg, strategy="active", mode="dry-run", rounds=3, run_tag="ut", skip_crops=True)
            random_rows = run_experiment(cfg, al_cfg, strategy="random", mode="dry-run", rounds=3, run_tag="ut", skip_crops=True)

            self.assertEqual(len(active_rows), 4)  # Round 0..3
            self.assertEqual(len(random_rows), 4)
            # Monotonic data growth
            self.assertLess(active_rows[0]["train_images"], active_rows[3]["train_images"])
            # E2E F1 improves from Round 0 to Round 3 in dry-run simulation
            self.assertGreater(active_rows[3]["overall"]["e2e_f1"], active_rows[0]["overall"]["e2e_f1"])
            # Verify exported YOLO-OBB label exists and LS import JSON is valid
            yolo_lbl = root / "data" / "exports" / "ut" / "active" / "v3" / "yolo_obb" / "dataset.yaml"
            self.assertTrue(yolo_lbl.exists())
            ls_json = root / "runs" / "ut" / "active" / "round_1" / "ls_import.json"
            self.assertTrue(ls_json.exists())
            ls_payload = json.loads(ls_json.read_text(encoding="utf-8"))
            self.assertEqual(len(ls_payload), 8)
            # Verify exporter rejects tampered eval leakage
            bad_manifest = manifests / "bad.jsonl"
            write_jsonl([eval_recs[0]], bad_manifest)
            with self.assertRaises(RuntimeError):
                export_round_bundle(
                    bad_manifest,
                    manifests / "eval_frozen.jsonl",
                    manifests / "eval_frozen.sha256",
                    root,
                    root / "data" / "exports" / "bad",
                    root / "data" / "crops",
                    cfg,
                    skip_crops=True,
                )

    def test_parsers_with_tiny_images(self) -> None:
        # Only run if Pillow is available
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "data" / "raw" / "ic15"
            gt_dir = root / "gt"
            img_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)
            Image.new("RGB", (200, 100), (255, 255, 255)).save(img_dir / "img_1.jpg")
            (gt_dir / "gt_img_1.txt").write_text("10,10,100,10,100,40,10,40,OPEN\n", encoding="utf-8")

            recs = parse_icdar_like(img_dir, gt_dir, "icdar2015", root, "train", False)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].regions[0].text, "OPEN")

            p_txt = root / "paddle_det.txt"
            p_txt.write_text('img_1.jpg\t[{"transcription": "你好", "points": [[10,10],[120,10],[120,50],[10,50]]}]\n', encoding="utf-8")
            recs2 = parse_paddle_det_txt(img_dir, p_txt, "art", root, "train")
            self.assertEqual(len(recs2), 1)
            self.assertEqual(recs2[0].regions[0].text, "你好")
            self.assertEqual(len(read_jsonl(root / "nonexistent.jsonl")), 0)


if __name__ == "__main__":
    unittest.main()
