"""Tests for the chat-v1 SFT dataset generator (deterministic artifact)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate_sft_chat_v1 as gen


class GenerateSftChatV1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="byva-sft-chat-v1-test-"))
        gen.generate(cls.tmp / "run1")
        gen.generate(cls.tmp / "run2")
        cls.train = [
            json.loads(line)
            for line in (cls.tmp / "run1" / "train.jsonl").read_text().splitlines()
        ]
        cls.heldout = [
            json.loads(line)
            for line in (cls.tmp / "run1" / "heldout.jsonl").read_text().splitlines()
        ]
        cls.manifest = json.loads((cls.tmp / "run1" / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_deterministic_across_runs(self):
        for name in ("train.jsonl", "heldout.jsonl", "manifest.json"):
            run1 = (self.tmp / "run1" / name).read_bytes()
            run2 = (self.tmp / "run2" / name).read_bytes()
            self.assertEqual(run1, run2, name)

    def test_expected_totals(self):
        # 12 categories; programmatic categories: list3 200 combos,
        # arithmetic 120 draws, list-followup 120 combos (each x2 langs).
        expected_total = (
            len(gen.SMALL_TALK)
            + len(gen.IDENTITY_CAPABILITIES)
            + len(gen.DEFINITIONS)
            + len(gen.COUNTING)
            + len(gen.WORD_SENTENCES) * 2
            + len(gen.DICTIONARY) * 2
            + len(gen.UNKNOWN_QA_ID) + len(gen.UNKNOWN_QA_EN)
            + gen.LIST3_COMBOS * 2
            + gen.FOLLOWUP_ARITHMETIC_COMBOS * 2
            + gen.FOLLOWUP_LIST_COMBOS * 2
            + len(gen.DICTIONARY) * 2
            + len(gen.CAPITALS) * 4
        )
        self.assertEqual(self.manifest["counts"]["total"], expected_total)
        self.assertEqual(
            self.manifest["counts"]["train"] + self.manifest["counts"]["heldout"],
            len(self.train) + len(self.heldout),
        )
        self.assertEqual(len(self.train), self.manifest["counts"]["train"])
        self.assertEqual(len(self.heldout), self.manifest["counts"]["heldout"])

    def test_ids_match_canonical_text_formula(self):
        for row in self.train + self.heldout:
            expected = gen.example_id(row["prompt"], row["response"])
            self.assertEqual(row["id"], expected)

    def test_rows_sorted_by_id_and_unique(self):
        for rows in (self.train, self.heldout):
            ids = [row["id"] for row in rows]
            self.assertEqual(ids, sorted(ids))
            self.assertEqual(len(set(ids)), len(ids))
            self.assertTrue(all(len(i) == 16 for i in ids))

    def test_flatten_v1_field_shape(self):
        for row in self.train + self.heldout:
            self.assertEqual(set(row), {"id", "prompt", "response"})

    def test_nonempty_and_sentence_bounded_responses(self):
        for row in self.train + self.heldout:
            self.assertTrue(row["prompt"].strip())
            self.assertTrue(row["response"].strip())
            sentences = [s for s in row["response"].replace("!", ".").replace("?", ".").split(".") if s.strip()]
            self.assertLessEqual(len(sentences), 3, row["response"])

    def test_nfc_normalization(self):
        import unicodedata

        for row in self.train + self.heldout:
            for field in ("prompt", "response"):
                self.assertEqual(
                    unicodedata.normalize("NFC", row[field]), row[field]
                )

    def test_bilingual_content(self):
        train_text = "\n".join(row["prompt"] for row in self.train)
        self.assertIn("Apa", train_text)
        self.assertIn("What", train_text)
        self.assertIn("Sebutkan", train_text)
        self.assertIn("How", train_text)

    def test_heldout_disjoint_and_per_category_tenth(self):
        train_ids = {row["id"] for row in self.train}
        heldout_ids = {row["id"] for row in self.heldout}
        self.assertFalse(train_ids & heldout_ids)
        ratio = len(self.heldout) / (len(self.train) + len(self.heldout))
        self.assertGreater(ratio, 0.05)
        self.assertLess(ratio, 0.15)

    def test_refusal_responses_are_honest(self):
        allowed_id = set(gen.REFUSALS_ID)
        allowed_en = set(gen.REFUSALS_EN)
        count = 0
        for row in self.train:
            if row["prompt"].startswith("Berapa jumlah penduduk Jakarta"):
                self.assertIn(row["response"], allowed_id)
                count += 1
            if row["prompt"].startswith("What is the current population of Jakarta"):
                self.assertIn(row["response"], allowed_en)
                count += 1
        self.assertEqual(count, 2)

    def test_translation_ground_truth(self):
        dictionary = dict(gen.DICTIONARY)
        reverse = {en: fid for fid, en in gen.DICTIONARY}
        for row in self.train:
            prompt = row["prompt"]
            if prompt.startswith("Apa bahasa Inggrisnya '"):
                word = prompt.split("'")[1]
                self.assertTrue(row["response"].endswith(f"adalah {dictionary[word]}."))
            elif prompt.startswith("What is the Indonesian word for '"):
                word = prompt.split("'")[1]
                self.assertTrue(row["response"].endswith(f"is {reverse[word]}."))

    def test_gate_pairs_excluded_from_followup_arithmetic(self):
        excluded = {gen.GATE_ADD_PAIR, gen.GATE_MULTIPLY_PAIR}
        for row in self.train + self.heldout:
            head = row["prompt"].splitlines()[0]
            if head.startswith("Hitung") and "kali" in head:
                a = int(head.split("kali")[0].split()[-1])
                b = int(head.split("kali")[1].split(".")[0])
                self.assertNotIn((a, b), excluded, row["prompt"])

    def test_followup_prompts_carry_flattened_history(self):
        followups = 0
        for row in self.train:
            if row["prompt"].startswith("User: "):
                self.assertIn("\nbyva: ", row["prompt"])
                self.assertEqual(row["prompt"].count("User: "), 2)
                followups += 1
        self.assertGreater(followups, 400)

    def test_followup_arithmetic_ground_truth(self):
        for row in self.train + self.heldout:
            prompt = row["prompt"]
            if "Sekarang tambahkan" not in prompt:
                continue
            head = prompt.splitlines()[0]
            a = int(head.split("kali")[0].split()[-1])
            b = int(head.split("kali")[1].split(".")[0])
            c = int(prompt.splitlines()[-1].replace("User: Sekarang tambahkan ", "").rstrip("."))
            self.assertIn(str(a * b + c), row["response"])

    def test_followup_list_ground_truth(self):
        for row in self.train:
            if not row["prompt"].startswith("User: Sebutkan 3 warna."):
                continue
            colors = [
                c.strip()
                for c in row["prompt"].splitlines()[1]
                .rsplit(": ", 1)[1]
                .rstrip(".")
                .replace(" dan ", ", ")
                .split(",")
            ]
            if "warna pertama" in row["prompt"]:
                self.assertEqual(row["response"], f"Warna pertama tadi adalah {colors[0]}.")
            elif "warna terakhir" in row["prompt"]:
                self.assertEqual(row["response"], f"Warna terakhir tadi adalah {colors[-1]}.")

    def test_manifest_hashes_match_files(self):
        self.assertEqual(
            self.manifest["train_sha256"],
            hashlib.sha256((self.tmp / "run1" / "train.jsonl").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            self.manifest["heldout_sha256"],
            hashlib.sha256((self.tmp / "run1" / "heldout.jsonl").read_bytes()).hexdigest(),
        )

    def test_cli_run_matches_direct_generation(self):
        out = self.tmp / "cli"
        result = subprocess.run(
            [sys.executable, "training/generate_sft_chat_v1.py", "--out-dir", str(out)],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (out / "train.jsonl").read_bytes(),
            (self.tmp / "run1" / "train.jsonl").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
