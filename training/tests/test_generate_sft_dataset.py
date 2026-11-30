"""Tests for the BYVA-owned SFT dataset generator."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))

import generate_sft_dataset as gen  # noqa: E402


def generate(out_dir: Path) -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "training" / "generate_sft_dataset.py"),
         "--out-dir", str(out_dir)],
        check=True, capture_output=True, text=True,
    )


class GenerateSftDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out_a = Path(cls.tmp.name) / "a"
        cls.out_b = Path(cls.tmp.name) / "b"
        generate(cls.out_a)
        generate(cls.out_b)
        cls.train = [json.loads(line) for line in (cls.out_a / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.heldout = [json.loads(line) for line in (cls.out_a / "heldout.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.manifest = json.loads((cls.out_a / "manifest.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_deterministic_across_runs(self):
        for name in ("train.jsonl", "heldout.jsonl", "manifest.json"):
            self.assertEqual(
                (self.out_a / name).read_bytes(), (self.out_b / name).read_bytes(),
                f"{name} is not byte-identical across runs",
            )

    def test_manifest_counts_match_files(self):
        self.assertEqual(self.manifest["counts"]["train"], len(self.train))
        self.assertEqual(self.manifest["counts"]["heldout"], len(self.heldout))
        self.assertEqual(self.manifest["seed"], gen.SEED)
        for name, digest in self.manifest["files"].items():
            actual = hashlib.sha256((self.out_a / name).read_bytes()).hexdigest()
            self.assertEqual(digest, actual)

    def test_ids_match_canonical_text_formula(self):
        for row in self.train + self.heldout:
            text = gen.nfc(row["prompt"]) + "\n" + gen.nfc(row["response"])
            for field in ("tools_spec", "tool_call", "tool_result"):
                if field in row:
                    text += "\n" + gen.nfc(row[field])
            expected = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            self.assertEqual(row["id"], expected)

    def test_tool_results_match_computed_ground_truth(self):
        for row in self.train + self.heldout:
            if "tool_call" not in row:
                continue
            call = json.loads(row["tool_call"])
            args = call["arguments"]
            if call["name"] == "add":
                self.assertEqual(json.loads(row["tool_result"]), {"sum": args["a"] + args["b"]})
            elif call["name"] == "multiply":
                self.assertEqual(json.loads(row["tool_result"]), {"product": args["a"] * args["b"]})
            else:
                self.fail(f"unknown tool {call['name']}")
            self.assertEqual(row["tools_spec"], gen.TOOLS_SPEC)

    def test_heldout_pairs_disjoint_from_train(self):
        def pairs(rows):
            return {
                (json.loads(r["tool_call"])["arguments"]["a"], json.loads(r["tool_call"])["arguments"]["b"])
                for r in rows if "tool_call" in r
            }

        train_pairs, heldout_pairs = pairs(self.train), pairs(self.heldout)
        self.assertFalse(train_pairs & heldout_pairs)
        for a, b in heldout_pairs:
            self.assertGreaterEqual(min(a, b), gen.HELDOUT_OPERAND_MIN)
        for a, b in train_pairs:
            self.assertLessEqual(max(a, b), gen.TRAIN_OPERAND_MAX)

    def test_gate_pairs_excluded_from_train(self):
        tool_pairs = {
            (json.loads(r["tool_call"])["arguments"]["a"], json.loads(r["tool_call"])["arguments"]["b"])
            for r in self.train if "tool_call" in r
        }
        self.assertNotIn((6, 7), tool_pairs)
        self.assertNotIn((3, 4), tool_pairs)

    def test_heldout_countries_disjoint_from_train(self):
        train_prompts = {r["prompt"] for r in self.train}
        for row in self.heldout:
            self.assertNotIn(row["prompt"], train_prompts)

    def test_all_text_is_nfc(self):
        for row in self.train + self.heldout:
            for value in row.values():
                self.assertEqual(value, unicodedata.normalize("NFC", value))

    def test_expected_totals(self):
        self.assertEqual(len(self.train), 548)
        self.assertEqual(len(self.heldout), 52)
        self.assertEqual(len(self.train) + len(self.heldout), 600)
        identity = [r for r in self.train if "tools_spec" not in r]
        self.assertEqual(len(identity), 40)
        add = [r for r in self.train + self.heldout if "tool_call" in r and json.loads(r["tool_call"])["name"] == "add"]
        multiply = [r for r in self.train + self.heldout if "tool_call" in r and json.loads(r["tool_call"])["name"] == "multiply"]
        capitals = [r for r in self.train + self.heldout if "tool_call" not in r and "tools_spec" in r]
        self.assertEqual((len(add), len(multiply), len(capitals)), (220, 220, 120))

    def test_no_special_token_spelling(self):
        spellings = ("<|bos|>", "<|end|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>",
                     "<|tool|>", "<|think|>", "<|endthink|>", "<|tools|>", "<|endtools|>",
                     "<|call|>", "<|endcall|>", "<|result|>", "<|endresult|>")
        for row in self.train + self.heldout:
            for value in row.values():
                for spelling in spellings:
                    self.assertNotIn(spelling, value)


if __name__ == "__main__":
    unittest.main()
