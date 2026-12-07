#!/usr/bin/env python3
"""A/B bench: f32 vs bf16 tied-CE probability cache (D-0022 Path P).

Implements the experiment design in docs/BF16_PROBS_PROPOSAL.md:

- Arm A (control): default f32 probs cache.
- Arm B (treatment): `BYVA_TRAIN_BF16_PROBS=1`, bf16 cache with inline
  widening inside the GEMM kernels, f32 accumulation.

Both arms run the SAME Rust trainer, same synthetic shards, same seed, so
the only difference is the probability-cache precision. Runs are
INTERLEAVED (A B A B ...) to spread machine-noise drift across arms; the
noise band on this box is +-15-30%, so the decision rule requires the p50
delta to clear that band.

PyTorch is NOT needed: this A/B is Rust-vs-Rust (the K6 PyTorch baseline is
a separate gate).

Usage (from the repository root; builds the release CLI first):

    python3 training/bench_bf16_ab.py [--steps 40] [--pairs 5] [--workdir DIR]

Outputs a JSON result file and a human-readable summary under the workdir.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

STEP_LINE = re.compile(r"step (\d+)/(\d+) loss ([\d.]+) \(([\d.]+)(ns|µs|ms|s)/step\)")
UNIT_SECONDS = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0}

# byva-train-rust-checkpoint-v1 (D-0022) constants, mirrored from
# crates/trainer/src/checkpoint.rs.
CKPT_MAGIC = b"BYVATRCK"
CKPT_VERSION = 1
CKPT_DIGEST_LEN = 64

# The TINY bench protocol from bench_ne2410.py (D-0022): identical flags so
# the numbers stay comparable with the recorded K6 campaign.
MODEL_FLAGS = [
    "--d-model", "256", "--layers", "4", "--heads", "8", "--ffn", "1024",
    "--vocab", "32768", "--seq-len", "128",
    "--token-budget", "1024",
    "--lr", "1e-3", "--warmup", "0", "--floor-ratio", "1.0",
    "--weight-decay", "0.01", "--eval-every", "1000000", "--log-every", "1",
    "--seed", "1",
]

ID_WORDS = ["anak", "kota", "sungai", "buku", "hujan", "pagi", "sekolah", "pasar",
            "jalan", "hutan", "bintang", "laut", "angin", "bulan", "meja", "kertas"]
EN_WORDS = ["child", "city", "river", "book", "rain", "morning", "school", "market",
            "street", "forest", "star", "sea", "wind", "moon", "table", "paper"]


def cli_binary() -> Path:
    binary = REPO_ROOT / "target" / "release" / "byva-cli"
    if not binary.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "byva-cli"],
            cwd=REPO_ROOT, check=True, capture_output=True, text=True,
        )
    return binary


def ensure_shards(shards_dir: Path, doc_count: int = 600) -> None:
    """Deterministic bilingual corpus -> shards (built once, reused)."""
    if (shards_dir / "manifest.json").exists():
        return
    raw = shards_dir.parent / "raw.jsonl"
    if not raw.exists():
        lines = []
        for index in range(doc_count):
            lang = index % 2
            words = ID_WORDS if lang == 0 else EN_WORDS
            opener = "Pada hari" if lang == 0 else "On the day"
            sentences = []
            for s in range(6):
                w1 = words[(index + s) % len(words)]
                w2 = words[(index * 3 + s * 5) % len(words)]
                w3 = words[(index * 7 + s * 11) % len(words)]
                if lang == 0:
                    sentences.append(f"{opener} {index} ini, {w1} melihat {w2} di dekat {w3} dengan tenang.")
                else:
                    sentences.append(f"{opener} {index}, the {w1} watched the {w2} near the {w3} quietly.")
            lines.append(json.dumps({"text": " ".join(sentences)}, ensure_ascii=False))
        raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "training" / "build_shards.py"),
         "--input", str(raw), "--output-dir", str(shards_dir),
         "--docs-per-shard", "100"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )


def parse_steps(log_text: str) -> list[dict]:
    steps = []
    for match in STEP_LINE.finditer(log_text):
        step, total, loss, duration, unit = match.groups()
        steps.append({
            "step": int(step),
            "loss": float(loss),
            "seconds": float(duration) * UNIT_SECONDS[unit],
        })
    return steps


def run_arm(binary: Path, shards_dir: Path, workdir: Path, arm: str, steps: int) -> dict:
    out_path = workdir / f"ckpt_{arm}.ckpt"
    if out_path.exists():
        out_path.unlink()
    env = dict(**__import__("os").environ)
    if arm == "bf16":
        env["BYVA_TRAIN_BF16_PROBS"] = "1"
    else:
        env.pop("BYVA_TRAIN_BF16_PROBS", None)
    command = [
        str(binary), "train",
        "--shards", str(shards_dir),
        "--tokenizer", str(REPO_ROOT / "artifacts" / "tokenizer" / "byva-tokenizer-v1.json"),
        "--out", str(out_path),
        "--steps", str(steps),
        *MODEL_FLAGS,
    ]
    started = time.perf_counter()
    process = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(f"arm {arm} failed:\n{process.stdout[-2000:]}\n{process.stderr[-2000:]}")
    log = process.stdout + process.stderr
    parsed = parse_steps(log)
    if len(parsed) < steps:
        raise RuntimeError(f"arm {arm}: parsed {len(parsed)} steps, expected {steps}\n{log[-2000:]}")
    return {"arm": arm, "elapsed": elapsed, "steps": parsed, "log": log}


def load_checkpoint(path: Path) -> dict:
    """Stdlib loader for the v1 checkpoint: meta JSON + f32 params."""
    raw = path.read_bytes()
    payload, digest = raw[:-CKPT_DIGEST_LEN], raw[-CKPT_DIGEST_LEN:]
    if hashlib.sha256(payload).hexdigest() != digest.decode("ascii"):
        raise ValueError(f"sha256 mismatch in {path}")
    if payload[:8] != CKPT_MAGIC:
        raise ValueError(f"bad magic in {path}")
    version = int.from_bytes(payload[8:12], "little")
    if version != CKPT_VERSION:
        raise ValueError(f"bad checkpoint version {version}")
    meta_len = int.from_bytes(payload[12:20], "little")
    meta = json.loads(payload[20:20 + meta_len])
    body = payload[20 + meta_len:]
    values = array.array("f")
    values.frombytes(body[: len(body) // 4 * 4])
    param_total = sum(int(desc["len"]) for desc in meta["params"])
    return {
        "step": meta["step"],
        "loss_history": list(meta["loss_history"]),
        "params": values[:param_total].tolist(),
    }


def compare_checkpoints(path_a: Path, path_b: Path) -> dict:
    """Paired numeric comparison of one f32 run against one bf16 run."""
    a = load_checkpoint(path_a)
    b = load_checkpoint(path_b)
    history_a = a["loss_history"]
    history_b = b["loss_history"]
    common = min(len(history_a), len(history_b))
    loss_diffs = [abs(history_a[i] - history_b[i]) for i in range(common)]
    weight_diffs = [
        abs(x - y) for x, y in zip(a["params"], b["params"])
    ]
    return {
        "steps_compared": common,
        "max_abs_loss_diff": max(loss_diffs) if loss_diffs else 0.0,
        "final_loss_f32": history_a[-1] if history_a else None,
        "final_loss_bf16": history_b[-1] if history_b else None,
        "max_abs_weight_diff": max(weight_diffs) if weight_diffs else 0.0,
        "params_compared": len(weight_diffs),
    }


def summarize(runs: list[dict]) -> dict:
    times = [step["seconds"] for run in runs for step in run["steps"]]
    times.sort()

    def percentile(values: list[float], fraction: float) -> float:
        if not values:
            return float("nan")
        index = min(len(values) - 1, int(fraction * len(values)))
        return values[index]

    losses = [run["steps"][-1]["loss"] for run in runs]
    return {
        "runs": len(runs),
        "step_seconds_p50": percentile(times, 0.5),
        "step_seconds_p95": percentile(times, 0.95),
        "step_seconds_mean": statistics.fmean(times),
        "final_losses": losses,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--pairs", type=int, default=5, help="interleaved A/B pairs")
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/byva_bf16_ab"))
    args = parser.parse_args()

    workdir = args.workdir
    shards_dir = workdir / "shards"
    workdir.mkdir(parents=True, exist_ok=True)
    ensure_shards(shards_dir)

    binary = cli_binary()
    print(f"binary: {binary}", flush=True)
    print(f"protocol: {args.pairs} interleaved A/B pairs x {args.steps} steps", flush=True)

    arm_runs: dict[str, list[dict]] = {"f32": [], "bf16": []}
    paired_numeric: list[dict] = []
    for pair in range(args.pairs):
        for arm in ("f32", "bf16"):
            result = run_arm(binary, shards_dir, workdir, arm, args.steps)
            arm_runs[arm].append(result)
            p50 = statistics.median(step["seconds"] for step in result["steps"])
            final = result["steps"][-1]["loss"]
            print(
                f"pair {pair + 1}/{args.pairs} arm {arm}: "
                f"p50={p50*1000:.1f} ms/step final_loss={final:.4f}",
                flush=True,
            )
            # Keep one checkpoint per pair for the paired numeric comparison.
            kept = workdir / f"ckpt_{arm}_pair{pair}.ckpt"
            kept.unlink(missing_ok=True)
            (workdir / f"ckpt_{arm}.ckpt").rename(kept)

    paired_numeric = [
        compare_checkpoints(
            workdir / f"ckpt_f32_pair{pair}.ckpt",
            workdir / f"ckpt_bf16_pair{pair}.ckpt",
        )
        for pair in range(args.pairs)
    ]
    summary = {arm: summarize(runs) for arm, runs in arm_runs.items()}
    delta = (summary["f32"]["step_seconds_p50"] - summary["bf16"]["step_seconds_p50"])
    ratio = summary["bf16"]["step_seconds_p50"] / summary["f32"]["step_seconds_p50"]
    loss_gap = max(
        abs(a - b)
        for a in summary["f32"]["final_losses"]
        for b in summary["bf16"]["final_losses"]
    )
    report = {
        "protocol": {"steps_per_run": args.steps, "pairs": args.pairs,
                     "model_flags": MODEL_FLAGS, "seed": 1},
        "f32": summary["f32"],
        "bf16": summary["bf16"],
        "p50_ratio_bf16_over_f32": ratio,
        "p50_delta_seconds": delta,
        "max_final_loss_gap": loss_gap,
        "paired_numeric": paired_numeric,
        "worst_max_abs_loss_diff": max(p["max_abs_loss_diff"] for p in paired_numeric),
        "worst_max_abs_weight_diff": max(p["max_abs_weight_diff"] for p in paired_numeric),
    }
    result_path = workdir / "bf16_ab_result.json"
    result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    for arm in ("f32", "bf16"):
        s = summary[arm]
        print(f"{arm}: p50={s['step_seconds_p50']*1000:.1f} ms/step "
              f"p95={s['step_seconds_p95']*1000:.1f} ms/step "
              f"final_losses={[f'{x:.4f}' for x in s['final_losses']]}")
    print(f"p50 ratio bf16/f32: {ratio:.3f}  (delta {delta*1000:+.1f} ms/step)")
    print(f"max final-loss gap between arms: {loss_gap:.4f}")
    print(f"worst max-abs loss diff (paired, full precision): "
          f"{report['worst_max_abs_loss_diff']:.3e}")
    print(f"worst max-abs weight diff (paired, {paired_numeric[0]['params_compared']} params): "
          f"{report['worst_max_abs_weight_diff']:.3e}")
    print(f"result JSON: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
