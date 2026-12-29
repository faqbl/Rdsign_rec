"""Unit tests for closed-loop governance: code_version, PII redaction, feedback dedup/priority, and promotion gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.common import ImageRecord, TextRegion, get_code_version
from src.feedback.desensitize import audit_records_pii, redact_text
from src.feedback.queue import FeedbackQueue, compute_feedback_priority
from src.registry.model_registry import (
    evaluate_promotion_gate,
    register_version,
    switch_active_version,
)


class TestGovernance(unittest.TestCase):
    def test_code_version_shape(self) -> None:
        info = get_code_version(".")
        self.assertIn("git_commit", info)
        self.assertIn("version_tag", info)

    def test_pii_redaction_and_audit(self) -> None:
        txt = "联系 13812345678 或 test.user@example.com，身份证 11010119900101123X，价格 2025 元"
        sanitized, hits = redact_text(txt)
        self.assertNotIn("13812345678", sanitized)
        self.assertNotIn("test.user@example.com", sanitized)
        self.assertNotIn("11010119900101123X", sanitized)
        self.assertIn("2025", sanitized)
        self.assertEqual(hits["cn_mobile"], 1)
        self.assertEqual(hits["email"], 1)
        self.assertEqual(hits["cn_id_card"], 1)

        rec = ImageRecord(
            image_id="r1",
            image_path="a.jpg",
            width=100,
            height=100,
            sha256="abc",
            domain="user_feedback",
            original_split="train",
            regions=[TextRegion("x", [[0, 0], [10, 0], [10, 10], [0, 10]], "TEL 13900001111", "horizontal", False)],
        )
        rep = audit_records_pii([rec], apply_redaction=True)
        self.assertEqual(rep["affected_images"], 1)
        self.assertEqual(rep["hit_counts"]["cn_mobile"], 1)
        self.assertIn("[PHONE_REDACTED]", rec.regions[0].text)

    def test_feedback_dedup_priority_and_masking(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "dup.jpg"
            Image.new("RGB", (120, 80), (100, 100, 100)).save(img)
            q = FeedbackQueue(root / "fq")
            reg = TextRegion("r0", [[5, 5], [50, 5], [50, 30], [5, 30]], "ERR", "horizontal", False, 0.3, 0.2, "pred")

            e1 = q.enqueue(
                img,
                model_version="v3",
                verdict="有误",
                error_types=["box_shift"],
                corrected_text="电话 13800138000",
                regions=[reg],
                push_to_ls=False,
            )
            self.assertFalse(e1["deduplicated"])
            self.assertEqual(e1["report_count"], 1)
            self.assertIn("[PHONE_REDACTED]", e1["corrected_text"])

            # Duplicate anomaly on same image merges and escalates priority to P0
            e2 = q.enqueue(
                img,
                model_version="v3",
                verdict="有误",
                error_types=["missed_box", "text_error"],
                corrected_text="#2: CAFE",
                regions=[reg],
                push_to_ls=False,
            )
            self.assertTrue(e2["deduplicated"])
            self.assertEqual(e2["feedback_id"], e1["feedback_id"])
            self.assertEqual(e2["report_count"], 2)
            self.assertEqual(e2["priority"], "P0")
            self.assertEqual(q.get_stats()["total"], 1)
            self.assertEqual(q.get_stats()["duplicate_merges"], 1)

            tier_p2, _ = compute_feedback_priority(
                "incorrect",
                ["false_positive"],
                [TextRegion("r1", [[0, 0], [10, 0], [10, 10], [0, 10]], "OK", "horizontal", False, 0.95, 0.95, "pred")],
                report_count=1,
            )
            self.assertEqual(tier_p2, "P2")

    def test_promotion_gate_blocks_regression_and_allows_force(self) -> None:
        base = {"det_map50": 0.48, "e2e_f1": 0.32, "latency_ms_p50": 28.0, "images": 156}
        good = {"det_map50": 0.478, "e2e_f1": 0.325, "latency_ms_p50": 29.0, "images": 156}
        bad = {"det_map50": 0.40, "e2e_f1": 0.25, "latency_ms_p50": 60.0, "images": 156}
        self.assertTrue(evaluate_promotion_gate(good, base, same_testset=True)["passed"])
        res_bad = evaluate_promotion_gate(bad, base, same_testset=True)
        self.assertFalse(res_bad["passed"])
        self.assertGreaterEqual(len(res_bad["reasons"]), 3)

        with tempfile.TemporaryDirectory() as tmp:
            reg_p = Path(tmp) / "reg.json"
            act_p = Path(tmp) / "active.json"
            register_version(
                {"version_id": "base", "yolo_model_path": "a.pt", "metrics": base, "eval_manifest": "v3/test.jsonl", "dataset_version": "v3", "code_version": "abc123"},
                reg_p,
            )
            register_version(
                {"version_id": "bad", "yolo_model_path": "b.pt", "metrics": bad, "eval_manifest": "v3/test.jsonl"},
                reg_p,
            )
            switch_active_version("base", reg_p, act_p)
            with self.assertRaises(RuntimeError):
                switch_active_version("bad", reg_p, act_p, enforce_gate=True)
            switch_active_version("bad", reg_p, act_p, enforce_gate=True, force=True)


if __name__ == "__main__":
    unittest.main()
