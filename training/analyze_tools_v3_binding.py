#!/usr/bin/env python3
"""Argument-binding audit for the tools-v3 SFT dataset (stdlib-only).

Motivation: Colab session #7 (T4, d192/6L) found the SFT checkpoint learns
the tool-call FORMAT (4/4 format PASS) but fails ARGUMENT BINDING on
held-out gate pairs (e.g. emits a=9 for "6+7"). This script turns the
suspicions recorded in memory into measured facts about the dataset:

1. operand frequency per position (position-a / position-b skew),
2. reversed-twin coverage (how many (a,b) pairs also appear as (b,a)),
3. prompt-order vs call-order consistency,
4. answer-range exposure (sum / product ranges),
5. tokenizer representation shift between prompt, response, and call JSON
   (digit tokens merge with neighbours: "6 " vs "6" vs "13.").

Run::

    python3 training/analyze_tools_v3_binding.py [--out-dir /tmp/byva_sft_v3]

The script regenerates the dataset via the canonical generator, so the
audit is reproducible from a clean checkout (D-0007: dataset stays out of
Git; the generator is the source of truth).
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATOR = REPO_ROOT / "training" / "generate_sft_tools_v3.py"

# Replicates crates/tokenizer/src/lib.rs constants (must stay in sync).
SPECIAL_TOKEN_COUNT = 15
RESERVED_TOKEN_COUNT = 32
BYTE_TOKEN_BASE = SPECIAL_TOKEN_COUNT + RESERVED_TOKEN_COUNT
FIRST_MERGE_ID = BYTE_TOKEN_BASE + 256


def load_tokenizer() -> tuple[dict[tuple[int, int], int], dict[int, bytes]]:
    artifact = REPO_ROOT / "artifacts" / "tokenizer" / "byva-tokenizer-v1.json"
    data = json.loads(artifact.read_text(encoding="utf-8"))
    merges = data["merges"]
    id2bytes = {BYTE_TOKEN_BASE + b: bytes([b]) for b in range(256)}
    ranks: dict[tuple[int, int], int] = {}
    for rank, merge in enumerate(merges):
        ranks[(merge["left"], merge["right"])] = rank
        id2bytes[FIRST_MERGE_ID + rank] = (
            id2bytes[merge["left"]] + id2bytes[merge["right"]]
        )
    return ranks, id2bytes


def encode(text: str, ranks: dict[tuple[int, int], int]) -> list[int]:
    """Greedy lowest-rank BPE over raw byte tokens (mirrors lib.rs queue order)."""
    tokens = [BYTE_TOKEN_BASE + b for b in text.encode("utf-8")]
    while True:
        best_rank = None
        best_index = -1
        for index in range(len(tokens) - 1):
            rank = ranks.get((tokens[index], tokens[index + 1]))
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_index = index
        if best_index < 0:
            return tokens
        tokens[best_index : best_index + 2] = [FIRST_MERGE_ID + best_rank]


def analyze(
    rows: list[dict],
    ranks: dict[tuple[int, int], int],
    id2bytes: dict[int, bytes],
) -> dict:
    tool_rows = [row for row in rows if "tool_call" in row]
    pos_a: collections.Counter[int] = collections.Counter()
    pos_b: collections.Counter[int] = collections.Counter()
    order: collections.Counter[tuple[str, str]] = collections.Counter()
    pairs: dict[str, set[tuple[int, int]]] = collections.defaultdict(set)
    order_mismatch = 0
    for row in tool_rows:
        call = json.loads(row["tool_call"])
        a, b = call["arguments"]["a"], call["arguments"]["b"]
        name = call["name"]
        pos_a[a] += 1
        pos_b[b] += 1
        rel = "a>b" if a > b else "a==b" if a == b else "a<b"
        order[(name, rel)] += 1
        pairs[name].add((a, b))
        if f"{a}" not in row["prompt"] or f"{b}" not in row["prompt"]:
            order_mismatch += 1

    twins = {
        name: sum(1 for (a, b) in seen if (b, a) in seen)
        for name, seen in pairs.items()
    }
    sums = [
        json.loads(row["tool_result"])["sum"]
        for row in tool_rows
        if '"sum"' in row["tool_result"]
    ]
    products = [
        json.loads(row["tool_result"])["product"]
        for row in tool_rows
        if '"product"' in row["tool_result"]
    ]

    # Tokenizer representation shift: same value, three field contexts.
    repr_shift = {}
    for value in (6, 7, 3, 4, 9, 12):
        prompt_form = [id2bytes[t] for t in encode(f"{value} ", ranks)]
        call_form = [id2bytes[t] for t in encode(f"{value}", ranks)]
        repr_shift[str(value)] = {
            "prompt_token_count": len(prompt_form),
            "call_token_count": len(call_form),
            "prompt_first_token": prompt_form[0].decode("utf-8", "replace"),
            "call_first_token": call_form[0].decode("utf-8", "replace"),
            "same_first_token": prompt_form[0] == call_form[0],
        }

    return {
        "total_examples": len(rows),
        "tool_call_examples": len(tool_rows),
        "unique_pairs": {name: len(seen) for name, seen in pairs.items()},
        "reversed_twins": twins,
        "order_relation": {f"{k[0]}/{k[1]}": v for k, v in sorted(order.items())},
        "position_a_frequency": {str(v): pos_a[v] for v in sorted(pos_a)},
        "position_b_frequency": {str(v): pos_b[v] for v in sorted(pos_b)},
        "position_a_skew": {
            "min": min(pos_a.values()),
            "max": max(pos_a.values()),
            "argmax": max(pos_a, key=lambda v: pos_a[v]),
        },
        "prompt_order_mismatches": order_mismatch,
        "sum_range": [min(sums), max(sums)] if sums else None,
        "product_range": [min(products), max(products)] if products else None,
        "tokenizer_repr_shift": repr_shift,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/byva_sft_v3"))
    args = parser.parse_args()

    subprocess.run(
        [sys.executable, str(GENERATOR), "--out-dir", str(args.out_dir)],
        check=True,
    )
    rows = [
        json.loads(line)
        for line in (args.out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ranks, id2bytes = load_tokenizer()
    report = analyze(rows, ranks, id2bytes)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
