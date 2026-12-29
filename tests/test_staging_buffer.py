"""Unit tests for the StagingBuffer pull-split -> merge-public -> publish-clear lifecycle."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.common import ImageRecord, TextRegion, load_yaml, read_jsonl, sha256_file, write_jsonl
from src.staging.buffer import StagingBuffer


def _mk(img_id: str, domain: str, root: Path, source_cat: str) -> ImageRecord:
    p = root / "data" / "staging" / "imgs" / f"{img_id}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(f"{domain}-{img_id}".encode())
    return ImageRecord(
        image_id=img_id,
        image_path=p.relative_to(root).as_posix(),
        width=640,
        height=480,
        sha256=sha256_file(p),
        domain=domain,
        original_split="reviewed",
        regions=[TextRegion(f"{img_id}_r0", [[20, 20], [180, 20], [180, 60], [20, 60]], "HELLO", "horizontal", False, source="human")],
        meta={"source_category": source_cat},
    )


class TestStagingBufferLifecycle(unittest.TestCase):
    def test_seed_split_merge_publish_clear_and_no_double_pull(self) -> None:
        cfg = load_yaml("configs/project.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Prepare initial staged public_10 & test_5 manifests
            pub_dir = root / "data" / "staging" / "public_10"
            test_dir = root / "data" / "staging" / "test_5"
            pub_recs = [_mk(f"pub_{i}", "ctw1500", root, "public") for i in range(10)]
            test_recs = [_mk(f"tst_{i}", "total_text", root, "initial_self") for i in range(5)]
            write_jsonl(pub_recs, pub_dir / "public_10_manifest.jsonl")
            write_jsonl(test_recs, test_dir / "test_5_manifest.jsonl")

            buf = StagingBuffer(root)
            seeded = buf.seed_initial_if_needed()
            self.assertEqual(seeded, {"public_seeded": 10, "test_seeded": 5})

            st0 = buf.get_stats()
            self.assertEqual((st0["train_count"], st0["public_count"], st0["test_count"]), (0, 10, 5))

            # Pull 20 completed LS annotations -> unified split (test_ratio=0.2 => 16 train / 4 test)
            ls_done = [_mk(f"self_{i}", "total_text", root, "initial_self") for i in range(20)]
            pull_res = buf.ingest_and_split_records(ls_done, test_ratio=0.2, seed=42, default_source_category="initial_self")
            self.assertEqual(pull_res["added_train"], 16)
            self.assertEqual(pull_res["added_test"], 4)

            st1 = buf.get_stats()
            self.assertEqual((st1["train_count"], st1["public_count"], st1["test_count"]), (16, 10, 9))

            # Explicitly merge public into train (keeping provenance!)
            merge_res = buf.merge_public_into_train()
            self.assertEqual(merge_res["merged"], 10)
            st2 = buf.get_stats()
            self.assertEqual((st2["train_count"], st2["public_count"], st2["test_count"]), (26, 0, 9))
            self.assertEqual(st2["train_by_source"]["initial_self"], 16)
            self.assertEqual(st2["train_by_source"]["public"], 10)

            # Publish v0 -> immutable snapshot & buffer CLEARED to 0 / 0 / 0!
            m0 = buf.publish_and_clear(cfg, version="v0", val_ratio=0.15, seed=42, skip_crops=True, notes="v0")
            self.assertEqual(m0["total_images"], 35)
            self.assertEqual(m0["splits"]["test"]["images"], 9)
            self.assertEqual(m0["source_composition"]["overall"]["categories"]["initial_self"]["count"], 25)
            self.assertEqual(m0["source_composition"]["overall"]["categories"]["public"]["count"], 10)

            st_after = buf.get_stats()
            self.assertEqual((st_after["train_count"], st_after["public_count"], st_after["test_count"]), (0, 0, 0))
            self.assertEqual(st_after["suggested_next_version"], "v1")

            # Re-seeding must NOT resurrect already-published public_10/test_5
            reseed = buf.seed_initial_if_needed()
            self.assertEqual(reseed, {"public_seeded": 0, "test_seeded": 0})

            # Re-pulling same 20 LS annotations must skip ALL 20 (zero double-pull!)
            repull = buf.ingest_and_split_records(ls_done, test_ratio=0.2, seed=42)
            self.assertEqual(repull["added_train"], 0)
            self.assertEqual(repull["added_test"], 0)
            self.assertEqual(repull["skipped_already_staged_or_published"], 20)

            # Next round: 10 online_reflow annotations -> split & publish v1 with monotonic test growth!
            reflow_10 = [_mk(f"fb_{i}", "user_feedback", root, "online_reflow") for i in range(10)]
            buf.ingest_and_split_records(reflow_10, test_ratio=0.2, seed=42, default_source_category="online_reflow")
            m1 = buf.publish_and_clear(cfg, val_ratio=0.15, seed=42, skip_crops=True, notes="v1")
            self.assertEqual(m1["version"], "v1")
            self.assertEqual(m1["parent_version"], "v0")
            self.assertEqual(m1["total_images"], 45)

            v0_test = {r.sha256 for r in read_jsonl(root / "data" / "versions" / "v0" / "manifests" / "test.jsonl")}
            v1_test = {r.sha256 for r in read_jsonl(root / "data" / "versions" / "v1" / "manifests" / "test.jsonl")}
            self.assertTrue(v0_test.issubset(v1_test))
            self.assertEqual(len(v1_test), 11)
            self.assertEqual(buf.get_stats()["total_staged"], 0)


if __name__ == "__main__":
    unittest.main()
