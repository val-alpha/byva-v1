"""Tests for the tools-v3 SFT dataset generator (deterministic artifact)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate_sft_tools_v3 as gen


class GenerateSftToolsV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="byva-sft-v3-test-"))
        gen.generate(cls.tmp / "run1")
        gen.generate(cls.tmp / "run2")
        cls.rows = [
            json.loads(line)
            for line in (cls.tmp / "run1" / "train.jsonl").read_text().splitlines()
        ]
        cls.manifest = json.loads((cls.tmp / "run1" / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_deterministic_across_runs(self):
        run1 = (self.tmp / "run1" / "train.jsonl").read_bytes()
        run2 = (self.tmp / "run2" / "train.jsonl").read_bytes()
        self.assertEqual(run1, run2)

    def test_expected_totals(self):
        self.assertEqual(len(self.rows), 258)
        self.assertEqual(self.manifest["counts"]["identity"], 10)
        self.assertEqual(self.manifest["counts"]["tool_call"], 240)
        self.assertEqual(self.manifest["counts"]["direct_qa"], 8)
        self.assertEqual(self.manifest["counts"]["total"], 258)

    def test_ids_match_canonical_text_formula(self):
        for row in self.rows:
            expected = gen.example_id(
                row["prompt"], row["response"], row.get("tools_spec"),
                row.get("tool_call"), row.get("tool_result"),
            )
            self.assertEqual(row["id"], expected)

    def test_rows_sorted_by_id_and_unique(self):
        ids = [row["id"] for row in self.rows]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(all(len(i) == 16 for i in ids))

    def test_gate_pairs_excluded(self):
        def args(name):
            return {
                tuple(json.loads(r["tool_call"])["arguments"].values())
                for r in self.rows
                if r.get("tool_call") and f'"{name}"' in r["tool_call"]
            }

        self.assertNotIn((6, 7), args("add"))
        self.assertNotIn((3, 4), args("multiply"))

    def test_tool_results_match_computed_ground_truth(self):
        for row in self.rows:
            if not row.get("tool_call"):
                continue
            call = json.loads(row["tool_call"])
            a, b = call["arguments"]["a"], call["arguments"]["b"]
            if call["name"] == "add":
                self.assertEqual(json.loads(row["tool_result"])["sum"], a + b)
            elif call["name"] == "multiply":
                self.assertEqual(json.loads(row["tool_result"])["product"], a * b)
            else:
                self.fail(f"unexpected tool {call['name']}")
            self.assertIn(str(a + b if call["name"] == "add" else a * b), row["response"])

    def test_operand_range_and_pair_uniqueness(self):
        for name, count in (("add", 60), ("multiply", 60)):
            seen = {
                tuple(json.loads(r["tool_call"])["arguments"].values())
                for r in self.rows
                if r.get("tool_call") and f'"{name}"' in r["tool_call"]
            }
            self.assertEqual(len(seen), count)
            self.assertTrue(all(1 <= a <= 12 and 1 <= b <= 12 for a, b in seen))

    def test_bilingual_templates_per_pair(self):
        for r in self.rows:
            if not r.get("tool_call"):
                continue
            call = json.loads(r["tool_call"])
            a, b = call["arguments"]["a"], call["arguments"]["b"]
            if call["name"] == "add":
                self.assertTrue(
                    r["prompt"] in (f"Berapa {a} ditambah {b}?", f"What is {a} plus {b}?")
                )
            else:
                self.assertTrue(
                    r["prompt"] in (f"Hitung {a} kali {b}.", f"What is {a} times {b}?")
                )

    def test_field_shapes_per_category(self):
        identity = direct = tool = 0
        for row in self.rows:
            if row.get("tool_call"):
                self.assertIn("tools_spec", row)
                self.assertIn("tool_result", row)
                tool += 1
            elif row.get("tools_spec"):
                self.assertNotIn("tool_call", row)
                direct += 1
            else:
                self.assertNotIn("tools_spec", row)
                identity += 1
        self.assertEqual((identity, tool, direct), (10, 240, 8))

    def test_tools_spec_matches_d0027(self):
        self.assertEqual(
            gen.TOOLS_SPEC, "add(a:int,b:int); multiply(a:int,b:int)"
        )
        for row in self.rows:
            if row.get("tools_spec"):
                self.assertEqual(row["tools_spec"], gen.TOOLS_SPEC)

    def test_all_text_is_nfc(self):
        for row in self.rows:
            for value in (row["prompt"], row["response"]):
                self.assertEqual(unicodedata.normalize("NFC", value), value)

    def test_manifest_hashes_match_files(self):
        train = (self.tmp / "run1" / "train.jsonl").read_bytes()
        self.assertEqual(
            self.manifest["train_sha256"], hashlib.sha256(train).hexdigest()
        )
        self.assertEqual(self.manifest["seed"], gen.SEED)
        self.assertEqual(
            self.manifest["gate_excluded_pairs"],
            {"add": [6, 7], "multiply": [3, 4]},
        )

    def test_content_matches_sft_gpu_inline_dataset(self):
        """The canonical artifact must stay identical to sft_gpu.py's inline v3 set."""
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "session"))
            import sft_gpu  # noqa: PLC0415 (requires torch)
        except ModuleNotFoundError:
            self.skipTest("torch not installed; sft_gpu parity checked out-of-band")
        original = sft_gpu.tool_behavior_examples_v3()

        def key(ex):
            return tuple(
                ex.get(k)
                for k in ("prompt", "response", "tools_spec", "tool_call", "tool_result")
            )

        self.assertEqual(sorted(map(key, original)), sorted(map(key, self.rows)))


if __name__ == "__main__":
    unittest.main()
