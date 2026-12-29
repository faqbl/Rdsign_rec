"""Unit tests for reusable dataset version snapshots, provenance, and incremental test sets."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.common import ImageRecord, TextRegion, load_yaml, read_jsonl, sha256_file
from src.exporters.version_snapshot import (
    list_version_rows,
    load_ls_export_as_records,
    publish_dataset_version,
)


def _rec(img_id: str, domain: str, sha: str, root: Path, source_cat: str | None = None) -> ImageRecord:
    p = root / "data" / "raw" / domain / f"{img_id}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_bytes(f"img-{domain}-{img_id}-{sha}".encode())
    meta = {"source_category": source_cat} if source_cat else {}
    return ImageRecord(
        image_id=img_id,
        image_path=f"data/raw/{domain}/{img_id}.jpg",
        width=640,
        height=480,
        sha256=sha256_file(p),
        domain=domain,
        original_split="train",
        regions=[
            TextRegion(f"{img_id}_r0", [[50, 50], [220, 50], [220, 100], [50, 100]], "OPEN", "horizontal", False, source="human"),
        ],
        meta=meta,
    )


class TestDatasetVersionSnapshots(unittest.TestCase):
    def test_incremental_test_set_provenance_and_leakage_guards(self) -> None:
        cfg = load_yaml("configs/project.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vroot = root / "data" / "versions"

            # v0: 10 initial_self + 10 public
            batch_v0 = [_rec(f"self_{i}", "initial_self", f"s{i}", root, "initial_self") for i in range(10)] + [
                _rec(f"pub_{i}", "total_text", f"p{i}", root, "public") for i in range(10)
            ]
            m0 = publish_dataset_version(
                version="v0",
                new_records=batch_v0,
                repo_root=root,
                cfg=cfg,
                versions_root=vroot,
                test_ratio_new=0.2,
                val_ratio=0.2,
                test_min_new=1,
                seed=42,
                skip_crops=True,
                notes="cold start",
            )
            self.assertEqual(m0["total_images"], 20)
            self.assertGreater(m0["splits"]["test"]["images"], 0)
            self.assertEqual(m0["source_composition"]["overall"]["categories"]["initial_self"]["count"], 10)
            self.assertEqual(m0["source_composition"]["overall"]["categories"]["public"]["count"], 10)
            self.assertEqual(m0["source_composition"]["overall"]["categories"]["online_reflow"]["count"], 0)

            # Immutability check: cannot overwrite v0
            with self.assertRaises(RuntimeError):
                publish_dataset_version("v0", batch_v0, root, cfg, versions_root=vroot, skip_crops=True)

            # v1: 10 online_reflow + 2 duplicates of already-seen v0 records (must be skipped!)
            batch_v1 = [_rec(f"fb_{i}", "user_feedback", f"f{i}", root, "online_reflow") for i in range(10)] + [batch_v0[0], batch_v0[10]]
            m1 = publish_dataset_version(
                version="v1",
                new_records=batch_v1,
                repo_root=root,
                cfg=cfg,
                parent_version="v0",
                versions_root=vroot,
                test_ratio_new=0.2,
                val_ratio=0.2,
                test_min_new=1,
                seed=42,
                skip_crops=True,
                notes="round 1 online reflow",
            )
            self.assertEqual(m1["total_images"], 30)
            self.assertEqual(m1["skipped_already_seen"], 2)
            self.assertEqual(m1["delta_new_count"], 10)
            self.assertGreater(m1["delta_test_count"], 0)

            # Verify monotonic append-only test set & strict disjointness
            v0_test = {r.sha256 for r in read_jsonl(vroot / "v0" / "manifests" / "test.jsonl")}
            v1_test = {r.sha256 for r in read_jsonl(vroot / "v1" / "manifests" / "test.jsonl")}
            v1_train = {r.sha256 for r in read_jsonl(vroot / "v1" / "manifests" / "train.jsonl")}
            v1_val = {r.sha256 for r in read_jsonl(vroot / "v1" / "manifests" / "val.jsonl")}

            self.assertTrue(v0_test.issubset(v1_test))
            self.assertGreater(len(v1_test), len(v0_test))
            self.assertEqual(len(v1_test & v1_train), 0)
            self.assertEqual(len(v1_test & v1_val), 0)
            self.assertEqual(len(v1_train & v1_val), 0)

            # Verify exact provenance percentages sum to ~100%
            src = m1["source_composition"]["overall"]["categories"]
            self.assertEqual(src["initial_self"]["count"], 10)
            self.assertEqual(src["public"]["count"], 10)
            self.assertEqual(src["online_reflow"]["count"], 10)
            self.assertAlmostEqual(
                src["initial_self"]["ratio_pct"] + src["public"]["ratio_pct"] + src["online_reflow"]["ratio_pct"],
                100.0,
                delta=0.1,
            )

            # Verify trainable outputs & snapshot assets exist
            self.assertTrue((vroot / "v1" / "yolo_obb" / "dataset.yaml").exists())
            self.assertTrue((vroot / "v1" / "ppocr_det" / "train_gt.txt").exists())
            self.assertTrue((vroot / "v1" / "ppocr_det" / "val_gt.txt").exists())
            self.assertTrue((vroot / "v1" / "ppocr_det" / "test_gt.txt").exists())
            self.assertTrue((vroot / "v1" / "SNAPSHOT_REPORT.md").exists())
            self.assertTrue((vroot / "v1" / "manifests" / "sha256sums.txt").exists())

            rows = list_version_rows(vroot)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][0], "v1")
            self.assertEqual(rows[1][9], "PASS")

    def test_load_ls_export_json_maps_online_reflow(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "data" / "feedback_queue" / "images" / "fb_001.jpg"
            img.parent.mkdir(parents=True)
            Image.new("RGB", (320, 200), (100, 100, 100)).save(img)

            export = [
                {
                    "id": 99,
                    "data": {
                        "image": "/data/local-files/?d=feedback_queue/images/fb_001.jpg",
                        "image_id": "fb_001",
                        "domain": "user_feedback",
                        "source_category": "online_reflow",
                    },
                    "annotations": [
                        {
                            "updated_at": "2026-12-27T12:00:00Z",
                            "was_cancelled": False,
                            "result": [
                                {
                                    "id": "r1",
                                    "type": "polygonlabels",
                                    "original_width": 320,
                                    "original_height": 200,
                                    "value": {"points": [[10, 10], [60, 10], [60, 40], [10, 40]], "polygonlabels": ["horizontal"]},
                                },
                                {
                                    "id": "r1",
                                    "type": "textarea",
                                    "value": {"text": ["COFFEE"]},
                                },
                            ],
                        }
                    ],
                }
            ]
            exp_path = root / "ls_export.json"
            exp_path.write_text(json.dumps(export), encoding="utf-8")

            recs = load_ls_export_as_records(exp_path, root)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].meta["source_category"], "online_reflow")
            self.assertEqual(recs[0].regions[0].text, "COFFEE")


if __name__ == "__main__":
    unittest.main()
