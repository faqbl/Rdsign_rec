"""Unit tests for training curve log/CSV parsing and JSON/PNG persistence."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.eval.training_curves import (
    generate_training_curves,
    parse_ppocr_rec_log,
    parse_yolo_results_csv,
)


class TestTrainingCurves(unittest.TestCase):
    def test_parse_yolo_csv_and_ppocr_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_0"
            yolo_dir = run_dir / "yolo_obb"
            yolo_dir.mkdir(parents=True)
            (yolo_dir / "results.csv").write_text(
                "epoch,train/box_loss,train/cls_loss,train/dfl_loss,train/angle_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
                "1,3.0,3.2,2.9,0.2,0.1,0.2,0.05,0.01\n"
                "2,2.5,2.7,2.4,0.1,0.3,0.4,0.22,0.09\n",
                encoding="utf-8",
            )
            (run_dir / "train.log").write_text(
                "[2026/12/27 20:58:00] ppocr INFO: epoch: [1/2], global_step: 5, lr: 0.0005, acc: 0.25, norm_edit_dis: 0.60, CTCLoss: 10.5, NRTRLoss: 2.1, loss: 12.6\n"
                "[2026/12/27 20:58:10] ppocr INFO: cur metric, acc: 0.30, norm_edit_dis: 0.65\n"
                "[2026/12/27 20:58:20] ppocr INFO: epoch: [2/2], global_step: 10, lr: 0.0002, acc: 0.55, norm_edit_dis: 0.80, CTCLoss: 6.2, NRTRLoss: 1.4, loss: 7.6\n",
                encoding="utf-8",
            )

            yd = parse_yolo_results_csv(yolo_dir / "results.csv")
            self.assertEqual(yd["epoch"], [1.0, 2.0])
            self.assertEqual(yd["metrics/mAP50(B)"], [0.05, 0.22])

            rd = parse_ppocr_rec_log(run_dir / "train.log")
            self.assertEqual(rd["train"]["step"], [5.0, 10.0])
            self.assertEqual(rd["train"]["acc"], [0.25, 0.55])
            self.assertEqual(rd["eval"]["acc"], [0.30])
            self.assertEqual(rd["eval"]["step"], [5.0])

            out = generate_training_curves(run_dir, final_metrics={"det_map50": 0.20, "rec_gt_exact_acc": 0.41})
            self.assertTrue(out["has_yolo"])
            self.assertTrue(out["has_rec"])
            saved = json.loads(Path(out["curves_json"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["final_test_metrics"]["det_map50"], 0.20)


if __name__ == "__main__":
    unittest.main()
