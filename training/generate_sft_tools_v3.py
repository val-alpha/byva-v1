#!/usr/bin/env python3
"""BYVA-owned SFT tools-v3 dataset generator (deterministic, stdlib-only).

Canonical home of the varied-operand tool dataset used by the phase-3
behavior pipeline (SFT v3 -> gate 8/8 PASS, see docs/PHASE3_REPORT.md
last addendum). Until now this dataset only existed inline in
`training/session/sft_gpu.py::tool_behavior_examples_v3`; this generator
emits it as a reproducible JSONL artifact so a Colab runtime loss can
never take it away again.

Composition (258 examples, bilingual id/en, D-0027 tool spec):
- 10 identity examples (no tools_spec),
- 240 tool-call examples: 60 distinct add pairs + 60 distinct multiply
  pairs, operands 1..12 drawn with random.Random(11) in the exact same
  draw order as sft_gpu.py, each pair in both languages,
- 8 no-tool direct answers (with tools_spec, without a call).

Held-out discipline: the gate probe pairs (6,7) for add and (3,4) for
multiply are excluded by construction, so the 8-check gate panel stays
held-out. All answers are computed in code, never hand-written (D-0012).

Every line carries ``id = sha256(canonical_text)[:16]`` where
``canonical_text`` mirrors ``crates/trainer/src/sft.rs`` exactly:
NFC(prompt) + "\\n" + NFC(response), then "\\n" + field for each of
tools_spec / tool_call / tool_result when present. Output is sorted by
id, so reruns are byte-identical; a manifest records counts and hashes.

Usage::

    python3 training/generate_sft_tools_v3.py --out-dir /tmp/byva_sft_v3

Outputs ``train.jsonl`` and ``manifest.json``. Datasets are reproducible
artifacts and stay out of Git (D-0007).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path

SEED = 11

TOOLS_SPEC = "add(a:int,b:int); multiply(a:int,b:int)"

OPERAND_MIN = 1
OPERAND_MAX = 12
ADD_PAIRS = 60
MULTIPLY_PAIRS = 60
GATE_ADD_PAIR = (6, 7)
GATE_MULTIPLY_PAIR = (3, 4)

ADD_ID_TEMPLATE = "Berapa {a} ditambah {b}?"
ADD_ID_RESPONSE = "{a} ditambah {b} sama dengan {r}."
ADD_EN_TEMPLATE = "What is {a} plus {b}?"
ADD_EN_RESPONSE = "{a} plus {b} equals {r}."

MULTIPLY_ID_TEMPLATE = "Hitung {a} kali {b}."
MULTIPLY_ID_RESPONSE = "{a} kali {b} sama dengan {r}."
MULTIPLY_EN_TEMPLATE = "What is {a} times {b}?"
MULTIPLY_EN_RESPONSE = "{a} times {b} equals {r}."

IDENTITY: list[tuple[str, str]] = [
    ("Siapa namamu?", "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
    ("Siapa yang membuatmu?", "Saya dibuat oleh BYV Dev Unorganization (BYV)."),
    ("Siapa developer kamu?", "Saya dikembangkan oleh BYV Dev Unorganization (BYV)."),
    ("Apa itu byva?", "byva adalah model bahasa kecil dari BYV Dev Unorganization (BYV)."),
    ("Siapa pemilik byva?", "byva milik BYV Dev Unorganization (BYV)."),
    ("What is your name?", "My name is byva, a small language model made by BYV Dev Unorganization (BYV)."),
    ("Who created you?", "I was created by BYV Dev Unorganization (BYV)."),
    ("Who made you?", "I was made by BYV Dev Unorganization (BYV)."),
    ("What is byva?", "byva is a small language model from BYV Dev Unorganization (BYV)."),
    ("Who owns byva?", "byva belongs to BYV Dev Unorganization (BYV)."),
]

DIRECT_QA: list[tuple[str, str]] = [
    ("Apa ibu kota Prancis?", "Ibu kota Prancis adalah Paris."),
    ("Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo."),
    ("Apa ibu kota Jerman?", "Ibu kota Jerman adalah Berlin."),
    ("Apa ibu kota Italia?", "Ibu kota Italia adalah Roma."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def canonical_text(
    prompt: str,
    response: str,
    tools_spec: str | None = None,
    tool_call: str | None = None,
    tool_result: str | None = None,
) -> str:
    text = f"{nfc(prompt)}\n{nfc(response)}"
    for value in (tools_spec, tool_call, tool_result):
        if value is not None:
            text += "\n" + nfc(value)
    return text


def example_id(*args: str) -> str:
    return hashlib.sha256(canonical_text(*args).encode("utf-8")).hexdigest()[:16]


def tool_call_json(name: str, a: int, b: int) -> str:
    return json.dumps({"name": name, "arguments": {"a": a, "b": b}}, separators=(",", ":"))


def sample_pairs(rng: random.Random, count: int, excluded: tuple[int, int]) -> list[tuple[int, int]]:
    """Draws `count` unique operand pairs in sft_gpu.py's exact draw order."""
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    while len(pairs) < count:
        a, b = rng.randint(OPERAND_MIN, OPERAND_MAX), rng.randint(OPERAND_MIN, OPERAND_MAX)
        if (a, b) in seen or (a, b) == excluded:
            continue
        seen.add((a, b))
        pairs.append((a, b))
    return pairs


def tool_examples_v3() -> list[dict]:
    """Byte-identical content to sft_gpu.py::tool_behavior_examples_v3()."""
    rng = random.Random(SEED)
    examples: list[dict] = []
    for prompt, response in IDENTITY:
        examples.append({"prompt": prompt, "response": response})
    for a, b in sample_pairs(rng, ADD_PAIRS, GATE_ADD_PAIR):
        for prompt, response in [
            (ADD_ID_TEMPLATE.format(a=a, b=b), ADD_ID_RESPONSE.format(a=a, b=b, r=a + b)),
            (ADD_EN_TEMPLATE.format(a=a, b=b), ADD_EN_RESPONSE.format(a=a, b=b, r=a + b)),
        ]:
            examples.append({
                "prompt": prompt,
                "response": response,
                "tools_spec": TOOLS_SPEC,
                "tool_call": tool_call_json("add", a, b),
                "tool_result": json.dumps({"sum": a + b}, separators=(",", ":")),
            })
    for a, b in sample_pairs(rng, MULTIPLY_PAIRS, GATE_MULTIPLY_PAIR):
        for prompt, response in [
            (MULTIPLY_ID_TEMPLATE.format(a=a, b=b), MULTIPLY_ID_RESPONSE.format(a=a, b=b, r=a * b)),
            (MULTIPLY_EN_TEMPLATE.format(a=a, b=b), MULTIPLY_EN_RESPONSE.format(a=a, b=b, r=a * b)),
        ]:
            examples.append({
                "prompt": prompt,
                "response": response,
                "tools_spec": TOOLS_SPEC,
                "tool_call": tool_call_json("multiply", a, b),
                "tool_result": json.dumps({"product": a * b}, separators=(",", ":")),
            })
    for prompt, response in DIRECT_QA:
        examples.append({"prompt": prompt, "response": response, "tools_spec": TOOLS_SPEC})
    return examples


def build_rows(examples: list[dict]) -> list[dict]:
    """Attaches the sft.rs canonical id and sorts by it (deterministic)."""
    rows = []
    for example in examples:
        row = dict(example)
        row["id"] = example_id(
            row["prompt"], row["response"], row.get("tools_spec"),
            row.get("tool_call"), row.get("tool_result"),
        )
        rows.append(row)
    rows.sort(key=lambda row: row["id"])
    return rows


def generate(out_dir: Path) -> None:
    rows = build_rows(tool_examples_v3())
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "generator": "training/generate_sft_tools_v3.py",
        "seed": SEED,
        "tools_spec": TOOLS_SPEC,
        "operand_range": [OPERAND_MIN, OPERAND_MAX],
        "gate_excluded_pairs": {
            "add": list(GATE_ADD_PAIR),
            "multiply": list(GATE_MULTIPLY_PAIR),
        },
        "counts": {
            "identity": len(IDENTITY),
            "tool_call": ADD_PAIRS * 2 + MULTIPLY_PAIRS * 2,
            "direct_qa": len(DIRECT_QA),
            "total": len(rows),
        },
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(rows)} examples -> {train_path}")
    print(f"manifest -> {out_dir / 'manifest.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("byva_sft_v3"))
    args = parser.parse_args()
    generate(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
