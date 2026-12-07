#!/usr/bin/env python3
"""A/B bench: P1 CE-chain bundle (probs arena + gtable row-major) vs baseline.

Preregistered P1 gate (docs/TRANSFORMER_BLOCK_AUDIT.md, 2026-12-07, recorded
BEFORE implementation and A/B). The identification REA found two independent
CE-chain mechanisms:

1. the blocked CE forward allocates a fresh ~128 MB probs buffer per step
   (the step's graph drops it); `BYVA_TRAIN_CE_PROBS_ARENA=1` recycles it
   through a bounded global pool (exact-length take, cap 2 buffers of
   >= 16 M cells, Drop-recycle);
2. the faer nn-form gtable GEMM's col-major-dst view showed a bimodal
   53-90 ms spread; `BYVA_TRAIN_GTABLE_ROW_MAJOR=1` computes the product
   into a plain row-major [k, n] scratch and transposes (the study's v2
   variant, bit-identical oracle, consistently fastest in both study runs).

- Arm A (control): `BYVA_TRAIN_CE_PROBS_ARENA=0 BYVA_TRAIN_GTABLE_ROW_MAJOR=0`
- Arm B (treatment): both flags `=1`.

D-0031 consequence: BOTH arms pin EVERY differing AND every default flag
explicitly - `BYVA_TRAIN_GEMM_BACKEND=faer BYVA_TRAIN_GRAPH_ARENA=1
BYVA_TRAIN_LN_AVX2=1 BYVA_TRAIN_CE_NN_FORM=1` on both sides, so the only
differences between arms are the two bundle flags.

Both arms run the SAME release binary built with the `faer-gemm` feature.
Same shards, same seed; runs are INTERLEAVED (A B A B ...) to spread
machine-noise drift across arms. The noise band on this box is +-15-30%, so
the decision rule requires the p50 delta to clear the full 10% win threshold
in BOTH independent windows (the REA headroom estimate was ~10-40 ms,
2-8% of the step - below the gate alone; the A/B decides, not the estimate).

Decision rule (preregistered):
1. parity PASS (loss <= 5e-3, weights <= 1e-3) AND p50 >= 10% faster in
   both windows -> adopt: flags stay opt-in; default flip is a follow-up
   D-00xx decision.
2. parity PASS but < 10% -> honest PARTIAL/FAIL, flags stay opt-in-off.
3. parity FAIL -> stop, flags stay opt-in-off.

Both mechanisms are expected to be bit-identical, so parity should read
0.000e+00.

Usage (from the repository root; builds the release CLI first):

    python3 training/bench_ce_bundle_ab.py [--steps 40] [--pairs 5] [--window 1] [--workdir DIR]

Outputs a JSON result file and a human-readable summary under the workdir.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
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

# Parity gates from training/parity_rust_ne2410.py (preregistered).
GATE_LOSS_ABS = 5e-3
GATE_WEIGHT_ABS = 1e-3
WIN_RATIO = 0.90

# The TINY bench protocol from bench_ne2410.py (D-0022): identical flags so
# the numbers stay comparable with the recorded K6 campaign and the
# bench_tb45_ab.py record.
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
    """Build once with the faer-gemm feature; both arms share this binary."""
    binary = REPO_ROOT / "target" / "release" / "byva-cli"
    subprocess.run(
        ["cargo", "build", "--release", "-p", "byva-cli",
         "--features", "faer-gemm"],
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


# Arm flags pinned EXPLICITLY for both arms (D-0031 consequence: new A/B
# harnesses must pin both arms' differing AND default flags). The shared
# pins hold the D-0031/D-0032 default state fixed; only the two P1 bundle
# flags differ between arms.
SHARED_FLAGS = {
    "BYVA_TRAIN_GEMM_BACKEND": "faer",
    "BYVA_TRAIN_GRAPH_ARENA": "1",
    "BYVA_TRAIN_LN_AVX2": "1",
    "BYVA_TRAIN_CE_NN_FORM": "1",
}

ARM_FLAGS = {
    "control": {
        **SHARED_FLAGS,
        "BYVA_TRAIN_CE_PROBS_ARENA": "0",
        "BYVA_TRAIN_GTABLE_ROW_MAJOR": "0",
    },
    "treatment": {
        **SHARED_FLAGS,
        "BYVA_TRAIN_CE_PROBS_ARENA": "1",
        "BYVA_TRAIN_GTABLE_ROW_MAJOR": "1",
    },
}

FLIP_KEYS = ("BYVA_TRAIN_GEMM_BACKEND", "BYVA_TRAIN_GRAPH_ARENA",
             "BYVA_TRAIN_LN_AVX2", "BYVA_TRAIN_CE_NN_FORM",
             "BYVA_TRAIN_CE_PROBS_ARENA", "BYVA_TRAIN_GTABLE_ROW_MAJOR")


def run_arm(binary: Path, shards_dir: Path, workdir: Path, arm: str, steps: int,
            tag: str) -> dict:
    out_path = workdir / f"ckpt_{arm}_{tag}.ckpt"
    if out_path.exists():
        out_path.unlink()
    env = dict(**os.environ)
    for key in FLIP_KEYS:
        env.pop(key, None)
    env.update(ARM_FLAGS[arm])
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
    """Paired numeric comparison of one control run against one treatment run."""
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
        "final_loss_control": history_a[-1] if history_a else None,
        "final_loss_treatment": history_b[-1] if history_b else None,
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


def run_window(binary: Path, shards_dir: Path, workdir: Path, window: int,
               pairs: int, steps: int) -> dict:
    window_dir = workdir / f"window{window}"
    window_dir.mkdir(parents=True, exist_ok=True)
    arm_runs: dict[str, list[dict]] = {"control": [], "treatment": []}
    for pair in range(pairs):
        for arm in ("control", "treatment"):
            result = run_arm(binary, shards_dir, workdir, arm, steps, f"w{window}p{pair}")
            arm_runs[arm].append(result)
            p50 = statistics.median(step["seconds"] for step in result["steps"])
            final = result["steps"][-1]["loss"]
            print(
                f"window {window} pair {pair + 1}/{pairs} arm {arm}: "
                f"p50={p50*1000:.1f} ms/step final_loss={final:.4f}",
                flush=True,
            )

    paired_numeric = [
        compare_checkpoints(
            workdir / f"ckpt_control_w{window}p{pair}.ckpt",
            workdir / f"ckpt_treatment_w{window}p{pair}.ckpt",
        )
        for pair in range(pairs)
    ]
    summary = {arm: summarize(runs) for arm, runs in arm_runs.items()}
    ratio = (
        summary["treatment"]["step_seconds_p50"]
        / summary["control"]["step_seconds_p50"]
    )
    delta = (
        summary["control"]["step_seconds_p50"]
        - summary["treatment"]["step_seconds_p50"]
    )
    worst_loss = max(p["max_abs_loss_diff"] for p in paired_numeric)
    worst_weight = max(p["max_abs_weight_diff"] for p in paired_numeric)
    parity_pass = worst_loss <= GATE_LOSS_ABS and worst_weight <= GATE_WEIGHT_ABS
    return {
        "window": window,
        "protocol": {"steps_per_run": steps, "pairs": pairs,
                     "model_flags": MODEL_FLAGS, "seed": 1,
                     "arm_flags": ARM_FLAGS},
        "control": summary["control"],
        "treatment": summary["treatment"],
        "p50_ratio_treatment_over_control": ratio,
        "p50_delta_seconds": delta,
        "paired_numeric": paired_numeric,
        "worst_max_abs_loss_diff": worst_loss,
        "worst_max_abs_weight_diff": worst_weight,
        "gates": {"loss_abs": GATE_LOSS_ABS, "weight_abs": GATE_WEIGHT_ABS,
                  "win_ratio": WIN_RATIO},
        "parity_pass": parity_pass,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--pairs", type=int, default=5, help="interleaved A/B pairs")
    parser.add_argument("--window", type=int, default=0,
                        help="run a single window (1 or 2); 0 = both windows")
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/byva_ce_bundle_ab"))
    args = parser.parse_args()

    workdir = args.workdir
    shards_dir = workdir / "shards"
    workdir.mkdir(parents=True, exist_ok=True)
    ensure_shards(shards_dir)

    binary = cli_binary()
    print(f"binary: {binary}", flush=True)
    print(f"protocol: {args.pairs} interleaved A/B pairs x {args.steps} steps", flush=True)

    windows = [1, 2] if args.window == 0 else [args.window]
    window_reports = []
    for window in windows:
        print(f"\n=== WINDOW {window} ===", flush=True)
        report = run_window(binary, shards_dir, workdir, window, args.pairs, args.steps)
        window_reports.append(report)
        result_path = workdir / f"window{window}" / "ce_bundle_ab_result.json"
        result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"window {window} result JSON: {result_path}")

    def win_verdict(report: dict) -> str:
        if not report["parity_pass"]:
            return "PARITY-FAIL"
        if report["p50_ratio_treatment_over_control"] <= WIN_RATIO:
            return "WIN"
        if report["p50_ratio_treatment_over_control"] <= 1.0 - 0.05:
            return "PARTIAL"
        return "NON-WIN"

    verdicts = [win_verdict(report) for report in window_reports]
    all_parity = all(report["parity_pass"] for report in window_reports)
    both_win = all(v == "WIN" for v in verdicts)
    if not all_parity:
        decision = "STOP (parity FAIL in at least one window) - flags stay opt-in-off"
    elif both_win and len(window_reports) == 2:
        decision = "ADOPT (parity PASS, >=10% faster in BOTH windows) - default flip is a follow-up D-00xx decision"
    elif both_win:
        decision = "WINDOW WIN (parity PASS, >=10% faster) - run the second window before adopting"
    elif all(v in ("WIN", "PARTIAL") for v in verdicts):
        decision = "PARTIAL (parity PASS, 5-10%) - recorded honestly, flags stay opt-in-off"
    else:
        decision = "NON-WIN (parity PASS, <5% or mixed) - recorded honestly, flags stay opt-in-off"

    combined = {
        "protocol": {"steps_per_run": args.steps, "pairs": args.pairs,
                     "model_flags": MODEL_FLAGS, "seed": 1,
                     "arm_flags": ARM_FLAGS,
                     "shard_and_binary_shared": True},
        "windows": window_reports,
        "window_verdicts": verdicts,
        "gates": {"loss_abs": GATE_LOSS_ABS, "weight_abs": GATE_WEIGHT_ABS,
                  "win_ratio": WIN_RATIO},
        "decision": decision,
    }
    combined_path = workdir / "ce_bundle_ab_result.json"
    combined_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    for report in window_reports:
        c = report["control"]
        t = report["treatment"]
        print(f"window {report['window']}: control p50={c['step_seconds_p50']*1000:.1f} ms/step "
              f"treatment p50={t['step_seconds_p50']*1000:.1f} ms/step "
              f"ratio={report['p50_ratio_treatment_over_control']:.3f} "
              f"parity={'PASS' if report['parity_pass'] else 'FAIL'} "
              f"(worst loss diff {report['worst_max_abs_loss_diff']:.3e}, "
              f"worst weight diff {report['worst_max_abs_weight_diff']:.3e})")
    print(f"window verdicts: {verdicts}")
    print(f"decision: {decision}")
    print(f"combined JSON: {combined_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
