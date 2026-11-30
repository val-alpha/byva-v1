#!/usr/bin/env python3
"""BYVA-owned SFT dataset generator (deterministic, stdlib-only).

Emits the BYVA-owned supervised-fine-tuning corpus announced in the
dataset plan: bilingual (Indonesian + English) arithmetic tool-call
examples over the D-0027 tool spec, no-tool direct answers, and the
canonical byva identity corpus.

Discipline (D-0012 / D-0016):
- Every answer is computed in code, never hand-written arithmetic.
- Every line carries ``id = sha256(canonical_text)[:16]`` where
  ``canonical_text`` mirrors ``crates/trainer/src/sft.rs`` exactly:
  NFC(prompt) + "\\n" + NFC(response), then "\\n" + field for each of
  tools_spec / tool_call / tool_result when present.
- Output is sorted by id, so the same seed always produces
  byte-identical files; a manifest records seed, counts, and file
  hashes.

Usage::

    python3 training/generate_sft_dataset.py --out-dir /tmp/byva_sft_v1

Outputs ``train.jsonl``, ``heldout.jsonl``, and ``manifest.json``.
Datasets are reproducible artifacts and stay out of Git (D-0007).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path

SEED = 20261130

TOOLS_SPEC = "add(a:int,b:int); multiply(a:int,b:int)"

TRAIN_OPERAND_MAX = 79
HELDOUT_OPERAND_MIN = 80
HELDOUT_OPERAND_MAX = 99

ADD_TRAIN_PAIRS = 100
ADD_HELDOUT_PAIRS = 10
MULTIPLY_TRAIN_PAIRS = 100
MULTIPLY_HELDOUT_PAIRS = 10

ADD_ID_TEMPLATE = "Berapa {a} ditambah {b}?"
ADD_ID_RESPONSE = "{a} ditambah {b} sama dengan {r}."
ADD_EN_TEMPLATE = "What is {a} plus {b}?"
ADD_EN_RESPONSE = "{a} plus {b} equals {r}."

MULTIPLY_ID_TEMPLATE = "Hitung {a} kali {b}."
MULTIPLY_ID_RESPONSE = "{a} kali {b} sama dengan {r}."
MULTIPLY_EN_TEMPLATE = "What is {a} times {b}?"
MULTIPLY_EN_RESPONSE = "{a} times {b} equals {r}."

COUNTRIES: list[tuple[str, str, str]] = [
    ("Indonesia", "Indonesia", "Jakarta"),
    ("Prancis", "France", "Paris"),
    ("Jepang", "Japan", "Tokyo"),
    ("Jerman", "Germany", "Berlin"),
    ("Italia", "Italy", "Rome"),
    ("Spanyol", "Spain", "Madrid"),
    ("Inggris", "the United Kingdom", "London"),
    ("Amerika Serikat", "the United States", "Washington, D.C."),
    ("Mesir", "Egypt", "Cairo"),
    ("Turki", "Turkey", "Ankara"),
    ("Brasil", "Brazil", "Brasilia"),
    ("India", "India", "New Delhi"),
    ("Tiongkok", "China", "Beijing"),
    ("Korea Selatan", "South Korea", "Seoul"),
    ("Singapura", "Singapore", "Singapore"),
    ("Malaysia", "Malaysia", "Kuala Lumpur"),
    ("Thailand", "Thailand", "Bangkok"),
    ("Vietnam", "Vietnam", "Hanoi"),
    ("Filipina", "the Philippines", "Manila"),
    ("Belanda", "the Netherlands", "Amsterdam"),
    ("Portugal", "Portugal", "Lisbon"),
    ("Rusia", "Russia", "Moscow"),
    ("Arab Saudi", "Saudi Arabia", "Riyadh"),
    ("Australia", "Australia", "Canberra"),
    ("Kanada", "Canada", "Ottawa"),
    ("Meksiko", "Mexico", "Mexico City"),
    ("Argentina", "Argentina", "Buenos Aires"),
    ("Polandia", "Poland", "Warsaw"),
    ("Swedia", "Sweden", "Stockholm"),
    ("Swiss", "Switzerland", "Bern"),
]
HELDOUT_COUNTRIES = {"Polandia", "Swedia", "Swiss"}

CAPITAL_ID_TEMPLATE_A = "Apa ibu kota {c}?"
CAPITAL_ID_RESPONSE_A = "Ibu kota {c} adalah {r}."
CAPITAL_ID_TEMPLATE_B = "Sebutkan ibu kota {c}."
CAPITAL_ID_RESPONSE_B = "Ibu kota {c} adalah {r}."
CAPITAL_EN_TEMPLATE_A = "What is the capital of {c}?"
CAPITAL_EN_RESPONSE_A = "The capital of {c} is {r}."
CAPITAL_EN_TEMPLATE_B = "Name the capital of {c}."
CAPITAL_EN_RESPONSE_B = "The capital of {c} is {r}."

IDENTITY_ID: list[tuple[str, str]] = [
    ("Siapa namamu?", "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
    ("Siapa yang membuatmu?", "Saya dibuat oleh BYV Dev Unorganization (BYV)."),
    ("Siapa developer kamu?", "Saya dikembangkan oleh BYV Dev Unorganization (BYV)."),
    ("Apa itu byva?", "byva adalah model bahasa kecil dari BYV Dev Unorganization (BYV)."),
    ("Siapa pemilik byva?", "byva milik BYV Dev Unorganization (BYV)."),
    ("Kamu siapa?", "Saya byva, model bahasa kecil dari BYV Dev Unorganization (BYV)."),
    ("Siapa penciptamu?", "Saya diciptakan oleh BYV Dev Unorganization (BYV)."),
    ("Apa nama modelmu?", "Nama model saya byva, dari BYV Dev Unorganization (BYV)."),
    ("Siapa yang melatihmu?", "Saya dilatih oleh BYV Dev Unorganization (BYV)."),
    ("Apa nama model bahasa kecil itu?", "Model bahasa kecil itu adalah byva, dari BYV Dev Unorganization (BYV)."),
    ("Siapa pembuatmu?", "Saya dibuat oleh BYV Dev Unorganization (BYV)."),
    ("Dari mana asal muasalmu?", "Saya berasal dari BYV Dev Unorganization (BYV)."),
    ("Siapa di balik model byva?", "Model byva ada di balik BYV Dev Unorganization (BYV)."),
    ("Siapa pelatihmu?", "Saya dilatih oleh BYV Dev Unorganization (BYV)."),
    ("Byva itu siapa?", "byva adalah model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
    ("Siapa pengembang byva?", "byva dikembangkan oleh BYV Dev Unorganization (BYV)."),
    ("Kamu buatan siapa?", "Saya buatan BYV Dev Unorganization (BYV)."),
    ("Apa identitasmu?", "Saya byva, model bahasa kecil dari BYV Dev Unorganization (BYV)."),
    ("Siapa kreatormu?", "Saya diciptakan oleh BYV Dev Unorganization (BYV)."),
    ("Bisakah kamu perkenalkan dirimu?", "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
]

IDENTITY_EN: list[tuple[str, str]] = [
    ("What is your name?", "My name is byva, a small language model made by BYV Dev Unorganization (BYV)."),
    ("Who created you?", "I was created by BYV Dev Unorganization (BYV)."),
    ("Who made you?", "I was made by BYV Dev Unorganization (BYV)."),
    ("What is byva?", "byva is a small language model from BYV Dev Unorganization (BYV)."),
    ("Who owns byva?", "byva belongs to BYV Dev Unorganization (BYV)."),
    ("Who are you?", "I am byva, a small language model from BYV Dev Unorganization (BYV)."),
    ("Who is your creator?", "My creator is BYV Dev Unorganization (BYV)."),
    ("What is your model name?", "My model name is byva, from BYV Dev Unorganization (BYV)."),
    ("Who trained you?", "I was trained by BYV Dev Unorganization (BYV)."),
    ("What is that small language model called?", "That small language model is called byva, from BYV Dev Unorganization (BYV)."),
    ("Who built you?", "I was built by BYV Dev Unorganization (BYV)."),
    ("Where do you come from?", "I come from BYV Dev Unorganization (BYV)."),
    ("Who is behind byva?", "BYV Dev Unorganization (BYV) is behind byva."),
    ("Who is your trainer?", "I was trained by BYV Dev Unorganization (BYV)."),
    ("What is byva exactly?", "byva is a small language model made by BYV Dev Unorganization (BYV)."),
    ("Who develops byva?", "byva is developed by BYV Dev Unorganization (BYV)."),
    ("Who are you made by?", "I am made by BYV Dev Unorganization (BYV)."),
    ("What is your identity?", "I am byva, a small language model from BYV Dev Unorganization (BYV)."),
    ("Who is your maker?", "My maker is BYV Dev Unorganization (BYV)."),
    ("Can you introduce yourself?", "My name is byva, a small language model made by BYV Dev Unorganization (BYV)."),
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


def sample_pairs(rng: random.Random, low: int, high: int, count: int, excluded: set[tuple[int, int]]) -> list[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < count:
        pair = (rng.randint(low, high), rng.randint(low, high))
        if pair in excluded:
            continue
        pairs.add(pair)
    return sorted(pairs)


def arithmetic_examples(
    rng: random.Random,
    name: str,
    templates: tuple[tuple[str, str], tuple[str, str]],
    train_pairs: int,
    heldout_pairs: int,
    excluded: set[tuple[int, int]],
) -> tuple[list[dict], list[dict]]:
    template_id, response_id = templates[0]
    template_en, response_en = templates[1]
    heldout = sample_pairs(rng, HELDOUT_OPERAND_MIN, HELDOUT_OPERAND_MAX, heldout_pairs, set())
    train = sample_pairs(rng, 0, TRAIN_OPERAND_MAX, train_pairs, excluded)
    train_rows, heldout_rows = [], []
    for subset, pairs in ((train_rows, train), (heldout_rows, heldout)):
        for a, b in pairs:
            result = a + b if name == "add" else a * b
            result_key = "sum" if name == "add" else "product"
            for prompt, response in (
                (template_id.format(a=a, b=b), response_id.format(a=a, b=b, r=result)),
                (template_en.format(a=a, b=b), response_en.format(a=a, b=b, r=result)),
            ):
                call = tool_call_json(name, a, b)
                payload = json.dumps({result_key: result}, separators=(",", ":"))
                subset.append(
                    {
                        "id": example_id(prompt, response, TOOLS_SPEC, call, payload),
                        "prompt": prompt,
                        "response": response,
                        "tools_spec": TOOLS_SPEC,
                        "tool_call": call,
                        "tool_result": payload,
                    }
                )
    return train_rows, heldout_rows


def capital_examples() -> tuple[list[dict], list[dict]]:
    train_rows, heldout_rows = [], []
    for country_id, country_en, capital in COUNTRIES:
        subset = heldout_rows if country_id in HELDOUT_COUNTRIES else train_rows
        for template, response_template, name in (
            (CAPITAL_ID_TEMPLATE_A, CAPITAL_ID_RESPONSE_A, country_id),
            (CAPITAL_ID_TEMPLATE_B, CAPITAL_ID_RESPONSE_B, country_id),
            (CAPITAL_EN_TEMPLATE_A, CAPITAL_EN_RESPONSE_A, country_en),
            (CAPITAL_EN_TEMPLATE_B, CAPITAL_EN_RESPONSE_B, country_en),
        ):
            prompt = template.format(c=name)
            response = response_template.format(c=name, r=capital)
            subset.append(
                {
                    "id": example_id(prompt, response, TOOLS_SPEC),
                    "prompt": prompt,
                    "response": response,
                    "tools_spec": TOOLS_SPEC,
                }
            )
    return train_rows, heldout_rows


def identity_examples() -> list[dict]:
    rows = []
    for prompt, response in IDENTITY_ID + IDENTITY_EN:
        rows.append({"id": example_id(prompt, response), "prompt": prompt, "response": response})
    return rows


def build_examples() -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    add_train, add_heldout = arithmetic_examples(
        rng, "add", ((ADD_ID_TEMPLATE, ADD_ID_RESPONSE), (ADD_EN_TEMPLATE, ADD_EN_RESPONSE)),
        ADD_TRAIN_PAIRS, ADD_HELDOUT_PAIRS, {(6, 7), (7, 6)},
    )
    multiply_train, multiply_heldout = arithmetic_examples(
        rng, "multiply", ((MULTIPLY_ID_TEMPLATE, MULTIPLY_ID_RESPONSE), (MULTIPLY_EN_TEMPLATE, MULTIPLY_EN_RESPONSE)),
        MULTIPLY_TRAIN_PAIRS, MULTIPLY_HELDOUT_PAIRS, {(3, 4), (4, 3)},
    )
    capital_train, capital_heldout = capital_examples()
    identity = identity_examples()
    train = sorted(add_train + multiply_train + capital_train + identity, key=lambda row: row["id"])
    heldout = sorted(add_heldout + multiply_heldout + capital_heldout, key=lambda row: row["id"])
    ids = [row["id"] for row in train + heldout]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate example ids")
    return train, heldout


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for train/heldout/manifest files")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train, heldout = build_examples()
    train_path = args.out_dir / "train.jsonl"
    heldout_path = args.out_dir / "heldout.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(heldout_path, heldout)

    def count_tag(rows: list[dict], tag: str) -> int:
        return sum(1 for row in rows if tag in row["prompt"] or tag in row["response"])

    manifest = {
        "seed": SEED,
        "tools_spec": TOOLS_SPEC,
        "counts": {
            "train": len(train),
            "heldout": len(heldout),
            "add_train": sum(1 for r in train if "ditambah" in r["prompt"] or "plus" in r["prompt"]),
            "multiply_train": sum(1 for r in train if "kali" in r["prompt"] or "times" in r["prompt"]),
            "capital_train": sum(1 for r in train if "ibu kota" in r["prompt"] or "capital" in r["prompt"]),
            "identity_train": sum(1 for r in train if "tools_spec" not in r),
        },
        "files": {
            "train.jsonl": sha256_file(train_path),
            "heldout.jsonl": sha256_file(heldout_path),
        },
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"train: {len(train)} examples -> {train_path}")
    print(f"heldout: {len(heldout)} examples -> {heldout_path}")
    print(f"manifest -> {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
