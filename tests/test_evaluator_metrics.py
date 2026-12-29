"""Unit tests for mAP@0.5, regression delta computation, and imaging-condition slices."""

from __future__ import annotations

import unittest

from src.common import ImageRecord, TextRegion
from src.eval.evaluator import (
    compute_detection_map50,
    compute_metric_delta,
    evaluate_predictions,
)


class TestEvaluatorUpgrades(unittest.TestCase):
    def test_map50_and_imaging_slices(self) -> None:
        r_low = ImageRecord(
            image_id="low_1",
            image_path="low_1.jpg",
            width=400,
            height=200,
            sha256="h1",
            domain="total_text",
            regions=[
                TextRegion("g0", [[10, 10], [110, 10], [110, 50], [10, 50]], "OPEN", "horizontal", False, source="gt"),
                TextRegion("g1", [[200, 10], [300, 10], [300, 50], [200, 50]], "CAFE", "horizontal", False, source="gt"),
            ],
            meta={"imaging": {"brightness_bucket": "lowlight", "sharpness_bucket": "blur", "geometry_bucket": "horizontal"}},
        )
        preds = {
            "low_1": [
                TextRegion("p0", [[10, 10], [110, 10], [110, 50], [10, 50]], "OPEN", "horizontal", False, det_score=0.95, rec_score=0.98, source="pred"),
                # False positive ranked BELOW the TP -> AP@0.5 should be 0.5 (1/2 recall at prec 1.0)
                TextRegion("p1", [[320, 120], [390, 120], [390, 180], [320, 180]], "NOISE", "horizontal", False, det_score=0.40, rec_score=0.50, source="pred"),
            ]
        }
        ap50 = compute_detection_map50([r_low], preds, iou_threshold=0.5)
        self.assertAlmostEqual(ap50, 0.5, places=3)

        metrics = evaluate_predictions(
            [r_low],
            preds,
            iou_threshold=0.5,
            decoupled_rec_metrics={"rec_gt_lines": 2, "rec_gt_exact_acc": 0.5, "rec_gt_1_minus_ned": 0.75},
            latency_stats={"latency_ms_p50": 12.5, "latency_ms_p95": 18.0},
            size_stats={"total_size_mb": 22.3},
        )
        self.assertAlmostEqual(metrics["overall"]["det_map50"], 0.5, places=3)
        self.assertEqual(metrics["overall"]["rec_gt_exact_acc"], 0.5)
        self.assertEqual(metrics["overall"]["latency_ms_p50"], 12.5)
        self.assertEqual(metrics["overall"]["total_size_mb"], 22.3)
        self.assertIn("brightness_bucket:lowlight", metrics["by_imaging_condition"])
        self.assertIn("sharpness_bucket:blur", metrics["by_imaging_condition"])

    def test_metric_delta(self) -> None:
        base = {"det_map50": 0.50, "rec_gt_exact_acc": 0.60, "e2e_f1": 0.45, "latency_ms_p50": 20.0, "total_size_mb": 30.0}
        cand = {"det_map50": 0.62, "rec_gt_exact_acc": 0.68, "e2e_f1": 0.55, "latency_ms_p50": 14.5, "total_size_mb": 12.0}
        d = compute_metric_delta(cand, base)
        self.assertAlmostEqual(d["delta_det_map50"], 0.12, places=4)
        self.assertAlmostEqual(d["delta_rec_gt_exact_acc"], 0.08, places=4)
        self.assertAlmostEqual(d["delta_latency_ms_p50"], -5.5, places=4)
        self.assertAlmostEqual(d["delta_total_size_mb"], -18.0, places=4)


if __name__ == "__main__":
    unittest.main()
