#!/usr/bin/env python3
"""Tests for the tools-v3 argument-binding audit script."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analyze_tools_v3_binding import (  # noqa: E402
    BYTE_TOKEN_BASE,
    analyze,
    encode,
    load_tokenizer,
)


class TokenizerReplicationTest(unittest.TestCase):
    """The audit must replicate crates/tokenizer byte-level BPE exactly."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ranks, cls.id2bytes = load_tokenizer()

    def decode(self, tokens: list[int]) -> str:
        return b"".join(self.id2bytes[t] for t in tokens).decode("utf-8")

    def test_single_digit_is_one_token(self) -> None:
        self.assertEqual(len(encode("7", self.ranks)), 1)

    def test_digit_space_merges_in_prompt_context(self) -> None:
        # "6 " is a single merged token in the prompt; bare "6" in JSON is another.
        self.assertEqual(len(encode("6 ", self.ranks)), 1)
        self.assertNotEqual(
            encode("6 ", self.ranks)[0], encode("6", self.ranks)[0]
        )

    def test_teens_and_twelves_are_single_tokens(self) -> None:
        for value in ("10", "11", "12"):
            self.assertEqual(len(encode(value, self.ranks)), 1)

    def test_round_trip(self) -> None:
        self.assertEqual(self.decode(encode("Berapa 6 ditambah 7?", self.ranks)), "Berapa 6 ditambah 7?")

    def test_byte_base_matches_lib_rs(self) -> None:
        # SPECIAL(15) + RESERVED(32) = 47; guards against constants drifting.
        self.assertEqual(BYTE_TOKEN_BASE, 47)


class AnalyzeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ranks, cls.id2bytes = load_tokenizer()

    def _rows(self) -> list[dict]:
        call = '{"name":"add","arguments":{"a":6,"b":7}}'
        return [
            {
                "prompt": "Berapa 6 ditambah 7?",
                "response": "6 ditambah 7 sama dengan 13.",
                "tools_spec": "add(a:int,b:int)",
                "tool_call": call,
                "tool_result": '{"sum":13}',
            },
            {
                "prompt": "Berapa 7 ditambah 6?",
                "response": "7 ditambah 6 sama dengan 13.",
                "tools_spec": "add(a:int,b:int)",
                "tool_call": '{"name":"add","arguments":{"a":7,"b":6}}',
                "tool_result": '{"sum":13}',
            },
        ]

    def test_reversed_twin_detected(self) -> None:
        report = analyze(self._rows(), self.ranks, self.id2bytes)
        self.assertEqual(report["unique_pairs"]["add"], 2)
        # Both (6,7) and (7,6) are present, so both count as reversed twins.
        self.assertEqual(report["reversed_twins"]["add"], 2)

    def test_order_relation_counts(self) -> None:
        report = analyze(self._rows(), self.ranks, self.id2bytes)
        self.assertEqual(report["order_relation"]["add/a<b"], 1)
        self.assertEqual(report["order_relation"]["add/a>b"], 1)
        self.assertNotIn("add/a==b", report["order_relation"])

    def test_prompt_order_mismatch_counted(self) -> None:
        rows = self._rows()
        rows.append(
            {
                "prompt": "Tanpa angka sama sekali?",
                "response": "x",
                "tools_spec": "add(a:int,b:int)",
                "tool_call": '{"name":"add","arguments":{"a":1,"b":2}}',
                "tool_result": '{"sum":3}',
            }
        )
        report = analyze(rows, self.ranks, self.id2bytes)
        self.assertEqual(report["prompt_order_mismatches"], 1)

    def test_repr_shift_flags_every_operand(self) -> None:
        report = analyze(self._rows(), self.ranks, self.id2bytes)
        for entry in report["tokenizer_repr_shift"].values():
            self.assertFalse(entry["same_first_token"])


if __name__ == "__main__":
    unittest.main()
