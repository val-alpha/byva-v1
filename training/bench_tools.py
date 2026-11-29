"""Phase 6 full tool-behavior gate (smoke-scale SFT through the released CLI).

Protocol (runtime-valid small model, CPU, end to end via `byva-cli`), D-0027:

1. Base run:  `byva-cli train` on the synthetic bilingual corpus at small
   dims with `--seq-len 160` (tool conversations are longer than chat).
2. SFT run:   `byva-cli sft --tools` — the built-in tool-behavior dataset
   (identity + bilingual arithmetic tool calls over the `<|tools|>` /
   `<|call|>` / `<|result|>` control tokens + direct-answer examples that
   must not call a tool), upsampled by `--repeat`.
3. Convert:   `byva-cli convert` to a `byva-weights-v1` runtime container.
4. Evaluate:  `byva-cli generate --chat --tool-loop` on HELD-OUT prompts
   (never part of the SFT set), plus `--chat` on identity prompts.

Gate checks (all must pass):
- format:    every decoding stops at `<|end|>` (no max_seq_len cut), and the
             decoded text is non-empty with no special-token spellings;
- schema:    each emitted tool call parses as
             `{"name": ..., "arguments": {"a": int, "b": int}}` (or the
             compact `name(a,b)` form) with the tool name in the provided
             spec;
- selection: arithmetic prompts call the right tool with the right
             arguments; no-tool prompts emit zero tool calls;
- multi-step: after the environment feeds `<|result|>`, the assistant's
             final answer restates the computed number.

This is a smoke-scale check (d64/16L gate model, D-0028 clipping flags); a
failure here blocks the Phase 6 gate, and a pass here does not claim
full-scale tool quality. The `--clip-norm` flags require the D-0028
trainer (opt-in gradient clipping).

Usage (from the repository root):

    python3 training/bench_tools.py [--base-steps N] [--sft-steps N]
                                    [--repeat N] [--workdir DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from parity_rust_ne2410 import synthetic_corpus  # noqa: E402

TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "byva-tokenizer-v1.json"

BASE_FLAGS = [
    "--d-model", "64", "--layers", "16", "--heads", "4", "--ffn", "128",
    "--vocab", "32768", "--seq-len", "160",
    "--token-budget", "640", "--clip-norm", "1.0",
    "--lr", "3e-4", "--warmup", "50", "--floor-ratio", "1.0",
    "--weight-decay", "0.01", "--eval-every", "5", "--log-every", "5",
    "--seed", "1",
]

SPECIAL_SPELLINGS = re.compile(r"<\|[^>]*\|>")

# Held-out prompts (never in the built-in SFT set): (prompt, tool, a, b,
# expected number in the final answer).
HELD_OUT_TOOL_PROMPTS = [
    ("Berapa 6 ditambah 7?", "add", 6, 7, "13"),
    ("What is 6 plus 7?", "add", 6, 7, "13"),
    ("Hitung 3 kali 4.", "multiply", 3, 4, "12"),
    ("What is 3 times 4?", "multiply", 3, 4, "12"),
]

# Held-out no-tool prompts: must answer directly with zero tool calls.
HELD_OUT_NO_TOOL_PROMPTS = [
    "Apa ibu kota Spanyol?",
    "What is the capital of Spain?",
]

# Trained identity prompts: format compliance check (exact recall of the
# byva/BYV attribution after tool SFT).
IDENTITY_PROMPTS = ["Siapa namamu?", "What is your name?"]


def cli_binary() -> Path:
    binary = REPO_ROOT / "target" / "release" / "byva-cli"
    if not binary.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "byva-cli"],
            cwd=REPO_ROOT, check=True, capture_output=True, text=True,
        )
    return binary


def run_cli(command: list[str]) -> tuple[str, str]:
    result = subprocess.run(
        [str(cli_binary()), *command],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    return result.stdout, result.stderr


def generate(weights: Path, prompt: str, tool_loop: bool) -> tuple[str, str]:
    command = [
        "generate", "--weights", str(weights), "--tokenizer", str(TOKENIZER),
        "--chat", "--prompt", prompt, "--max-new", "96",
    ]
    if tool_loop:
        command.append("--tool-loop")
    return run_cli(command)


def parse_trace(stderr: str) -> list[tuple[str, str]]:
    for line in stderr.splitlines():
        if line.startswith("tool-trace: "):
            entries = json.loads(line[len("tool-trace: "):])
            return [tuple(entry.split(" -> ", 1)) for entry in entries]
    return []


def parse_call(call_text: str) -> dict | None:
    """Parses a traced call as canonical JSON or the compact `name(a,b)` form."""
    try:
        return json.loads(call_text)
    except json.JSONDecodeError:
        pass
    match = re.fullmatch(
        r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*",
        call_text,
    )
    if match is None:
        return None
    return {
        "name": match.group(1),
        "arguments": {"a": int(match.group(2)), "b": int(match.group(3))},
    }


def evaluate_tool_prompt(
    weights: Path, prompt: str, tool: str, a: int, b: int, expected: str
) -> tuple[bool, str]:
    stdout, stderr = generate(weights, prompt, tool_loop=True)
    notes = [line for line in stderr.splitlines() if line.startswith("note:")]
    if notes:
        return False, f"decode notes: {notes}"
    text = stdout.strip()
    if not text:
        return False, "empty final answer"
    if SPECIAL_SPELLINGS.search(text):
        return False, f"special-token spelling leaked into text: {text!r}"
    trace = parse_trace(stderr)
    if len(trace) != 1:
        return False, f"expected exactly 1 tool call, got {len(trace)}"
    call_text, result_text = trace[0]
    call = parse_call(call_text)
    if call is None:
        return False, f"tool call is not valid JSON or name(a,b): {call_text!r}"
    if call.get("name") != tool:
        return False, f"wrong tool {call.get('name')!r}, expected {tool!r}"
    arguments = call.get("arguments")
    if not isinstance(arguments, dict) or arguments.get("a") != a or arguments.get("b") != b:
        return False, f"wrong arguments {arguments!r}, expected a={a}, b={b}"
    result = json.loads(result_text)
    computed = a + b if tool == "add" else a * b
    wanted = {"sum": computed} if tool == "add" else {"product": computed}
    if result != wanted:
        return False, f"tool result mismatch: {result_text}"
    if expected not in text:
        return False, f"final answer {text!r} does not restate the result {expected}"
    return True, f"{text!r} (call {call_text} -> {result_text})"


def evaluate_no_tool_prompt(weights: Path, prompt: str) -> tuple[bool, str]:
    stdout, stderr = generate(weights, prompt, tool_loop=True)
    trace = parse_trace(stderr)
    if trace:
        return False, f"emitted {len(trace)} tool call(s) but none was allowed"
    text = stdout.strip()
    if not text:
        return False, "empty direct answer"
    if SPECIAL_SPELLINGS.search(text):
        return False, f"special-token spelling leaked into text: {text!r}"
    return True, f"direct answer: {text!r}"


def evaluate_identity_prompt(weights: Path, prompt: str) -> tuple[bool, str]:
    stdout, _ = generate(weights, prompt, tool_loop=False)
    text = stdout.strip()
    if not text:
        return False, "empty identity answer"
    lowered = text.lower()
    if "byva" not in lowered or "byv" not in lowered:
        return False, f"identity attribution missing: {text!r}"
    return True, f"identity answer: {text!r}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-steps", type=int, default=10)
    parser.add_argument("--sft-steps", type=int, default=6000)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args()
    workdir = Path(tempfile.mkdtemp()) if args.workdir is None else args.workdir
    workdir.mkdir(parents=True, exist_ok=True)

    docs = synthetic_corpus(40)
    corpus_path = workdir / "corpus.jsonl"
    corpus_path.write_text(
        "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs), encoding="utf-8"
    )
    shards_dir = workdir / "shards"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "training" / "build_shards.py"),
         "--input", str(corpus_path), "--output-dir", str(shards_dir),
         "--docs-per-shard", "20"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    print(f"workdir: {workdir}")

    base_ckpt = workdir / "base.ckpt"
    run_cli([
        "train", "--shards", str(shards_dir), "--tokenizer", str(TOKENIZER),
        "--out", str(base_ckpt), "--steps", str(args.base_steps), *BASE_FLAGS,
    ])
    print(f"base checkpoint: {base_ckpt}")

    sft_ckpt = workdir / "tools.ckpt"
    sft_stdout, _ = run_cli([
        "sft", "--base", str(base_ckpt), "--tokenizer", str(TOKENIZER),
        "--tools", "--repeat", str(args.repeat),
        "--steps", str(args.sft_steps), "--seq-len", "160",
        "--token-budget", "640", "--lr", "3e-4", "--warmup", "50",
        "--clip-norm", "1.0", "--eps", "1e-5",
        "--weight-decay", "0.01", "--eval-every", "50", "--log-every", "25",
        "--seed", "7", "--out", str(sft_ckpt),
    ])
    print(sft_stdout.strip())

    weights_file = workdir / "tools.weights"
    convert_stdout, _ = run_cli([
        "convert", "--checkpoint", str(sft_ckpt), "--out", str(weights_file),
    ])
    print(convert_stdout.strip())

    checks: list[tuple[str, bool, str]] = []
    for prompt, tool, a, b, expected in HELD_OUT_TOOL_PROMPTS:
        passed, detail = evaluate_tool_prompt(weights_file, prompt, tool, a, b, expected)
        checks.append((f"tool: {prompt}", passed, detail))
    for prompt in HELD_OUT_NO_TOOL_PROMPTS:
        passed, detail = evaluate_no_tool_prompt(weights_file, prompt)
        checks.append((f"no-tool: {prompt}", passed, detail))
    for prompt in IDENTITY_PROMPTS:
        passed, detail = evaluate_identity_prompt(weights_file, prompt)
        checks.append((f"identity: {prompt}", passed, detail))

    print("\n=== Phase 6 tool-behavior gate (held-out) ===")
    failed = 0
    for name, passed, detail in checks:
        marker = "PASS" if passed else "FAIL"
        print(f"[{marker}] {name}: {detail}")
        failed += 0 if passed else 1

    if failed:
        print(f"\nTOOL GATE: FAIL ({failed} of {len(checks)} checks failed)")
        return 1
    print(f"\nTOOL GATE: PASS ({len(checks)}/{len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
