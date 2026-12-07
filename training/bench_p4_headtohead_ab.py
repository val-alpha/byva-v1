#!/usr/bin/env python3
"""P4 head-to-head: ne2410 Rust trainer vs the PyTorch reference on two
shapes (TINY + SMALL), preregistered in docs/TRANSFORMER_BLOCK_AUDIT.md
(2026-12-07, recorded BEFORE the runs).

Per (shape, window): 5 interleaved pairs, pair = (PyTorch 40 steps, Rust
40 steps), same init checkpoint (`--save-init`), same deterministic
cycling batches, same AdamW hyperparameters, fp32. Per-pair parity gates
(loss 5e-3, weight 1e-3) follow parity_rust_ne2410.py; a parity failure
aborts the measurement. The window statistic is the median of the pair
ratios p50(Rust)/p50(PyTorch); the K6 disposition rule (>= 2x PyTorch
throughput in BOTH windows for BOTH shapes) is applied in the docs, not
here - this harness only records measurements.

Usage (from the repository root; torch required):

    python3 training/bench_p4_headtohead_ab.py --shape tiny --window 1
    python3 training/bench_p4_headtohead_ab.py --shape small --window 1
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from parity_rust_ne2410 import (  # noqa: E402
    encode_shards,
    make_windows,
    rust_config_to_model_config,
    synthetic_corpus,
)
from train import DecoderOnlyTransformer  # noqa: E402

STEP_LINE = re.compile(r"step (\d+)/(\d+) loss ([\d.]+) \(([\d.]+)(ns|µs|ms|s)/step\)")
UNIT_SECONDS = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0}

CKPT_MAGIC = b"BYVATRCK"
CKPT_VERSION = 1
CKPT_DIGEST_LEN = 64

GATE_LOSS_ABS = 5e-3
GATE_WEIGHT_ABS = 1e-3

SHAPES = {
    "tiny": {"d_model": "256", "layers": "4", "heads": "8", "ffn": "1024"},
    "small": {"d_model": "512", "layers": "8", "heads": "8", "ffn": "2048"},
}

SHARED_FLAGS = [
    "--vocab", "32768", "--seq-len", "128",
    "--token-budget", "1024",
    "--lr", "1e-3", "--warmup", "0", "--floor-ratio", "1.0",
    "--weight-decay", "0.01", "--eval-every", "1000000", "--log-every", "1",
    "--seed", "1", "--optimizer", "adamw",
]

PINNED_ENV = {
    "BYVA_TRAIN_GEMM_BACKEND": "faer",
    "BYVA_TRAIN_GRAPH_ARENA": "1",
    "BYVA_TRAIN_LN_AVX2": "1",
    "BYVA_TRAIN_CE_NN_FORM": "1",
    "BYVA_TRAIN_RESHAPE_SINGLE_COPY": "0",
    "BYVA_TRAIN_CE_PROBS_ARENA": "0",
    "BYVA_TRAIN_GTABLE_ROW_MAJOR": "0",
    "BYVA_TRAIN_SOFTMAX_ILP4": "0",
    "BYVA_TRAIN_FUSED_CE": "0",
    "BYVA_TRAIN_BF16_PROBS": "0",
}
UNSET_ENV = [
    "BYVA_TRAIN_FMA", "BYVA_TRAIN_AVX512", "BYVA_TRAIN_SIMD",
    "BYVA_TRAIN_THREADS",
]


def cli_binary() -> Path:
    binary = REPO_ROOT / "target" / "release" / "byva-cli"
    if not binary.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "byva-cli", "--features", "faer-gemm"],
            cwd=REPO_ROOT, check=True, capture_output=True, text=True,
        )
    return binary


def ensure_shards(shards_dir: Path, doc_count: int = 600) -> None:
    if (shards_dir / "manifest.json").exists():
        return
    raw = shards_dir.parent / "raw.jsonl"
    if not raw.exists():
        raw.write_text(
            "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in synthetic_corpus(doc_count)),
            encoding="utf-8",
        )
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


def load_checkpoint(path: Path) -> dict:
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
    flat = torch.frombuffer(bytearray(values), dtype=torch.float32, count=len(values))
    cursor = 0
    params: dict[str, torch.Tensor] = {}
    for desc in meta["params"]:
        take = desc["len"]
        params[desc["name"]] = flat[cursor:cursor + take].clone().view(desc["shape"])
        cursor += take
    meta["_params"] = params
    return meta


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return ordered[index]


def run_rust(binary: Path, shards_dir: Path, workdir: Path, shape: str,
             pair: int, steps: int) -> dict:
    out_path = workdir / f"rust_{shape}_w{pair}.ckpt"
    init_path = workdir / f"init_{shape}_w{pair}.ckpt"
    for path in (out_path, init_path):
        if path.exists():
            path.unlink()
    env = dict(**os.environ)
    for key in UNSET_ENV:
        env.pop(key, None)
    env.update(PINNED_ENV)
    dims = SHAPES[shape]
    command = [
        str(binary), "train",
        "--shards", str(shards_dir),
        "--tokenizer", str(REPO_ROOT / "artifacts" / "tokenizer" / "byva-tokenizer-v1.json"),
        "--out", str(out_path),
        "--save-init", str(init_path),
        "--steps", str(steps),
        "--d-model", dims["d_model"], "--layers", dims["layers"],
        "--heads", dims["heads"], "--ffn", dims["ffn"],
        *SHARED_FLAGS,
    ]
    started = time.perf_counter()
    process = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(f"rust arm failed:\n{process.stdout[-2000:]}\n{process.stderr[-2000:]}")
    log = process.stdout + process.stderr
    parsed = parse_steps(log)
    if len(parsed) < steps:
        raise RuntimeError(f"rust arm: parsed {len(parsed)} steps, expected {steps}\n{log[-2000:]}")
    return {"steps": parsed, "elapsed": elapsed, "init_path": init_path, "out_path": out_path}


def run_pytorch(shards_dir: Path, rust: dict, shape: str, pair: int, steps: int) -> dict:
    init_meta = load_checkpoint(Path(rust["init_path"]))
    config = rust_config_to_model_config(init_meta["config"])
    model = DecoderOnlyTransformer(config)
    model.load_state_dict(init_meta["_params"], strict=True)
    model.train()
    tokens = encode_shards(shards_dir)
    seq_len = config.max_seq_len
    train_windows, _ = make_windows(tokens, seq_len)
    batch_size = init_meta["config"]["token_budget"] // seq_len
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    cursor, count = 0, len(train_windows)
    durations: list[float] = []
    losses: list[float] = []
    for _ in range(steps):
        rows = [(cursor + offset) % count for offset in range(batch_size)]
        batch_x = torch.tensor([train_windows[row][:seq_len] for row in rows], dtype=torch.long)
        batch_y = torch.tensor([train_windows[row][1:] for row in rows], dtype=torch.long)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch_y.reshape(-1))
        loss.backward()
        optimizer.step()
        durations.append(time.perf_counter() - started)
        cursor = (cursor + batch_size) % count
        losses.append(loss.item())

    final_meta = load_checkpoint(Path(rust["out_path"]))
    reference_params = dict(model.state_dict())
    weight_diff = 0.0
    for name, tensor in final_meta["_params"].items():
        diff = (reference_params[name] - tensor).abs().max().item()
        weight_diff = max(weight_diff, diff)
    return {"durations": durations, "losses": losses, "weight_diff": weight_diff}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=sorted(SHAPES), required=True)
    parser.add_argument("--window", type=int, choices=(1, 2), required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args()

    workdir = args.workdir or Path(__file__).resolve().parent / "research" / "p4_headtohead" / f"work_{args.shape}_w{args.window}"
    workdir.mkdir(parents=True, exist_ok=True)
    shards_dir = workdir.parent / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ensure_shards(shards_dir)

    binary = cli_binary()
    pairs = []
    for pair in range(1, args.pairs + 1):
        rust = run_rust(binary, shards_dir, workdir, args.shape, pair, args.steps)
        py = run_pytorch(shards_dir, rust, args.shape, pair, args.steps)

        rust_times = [s["seconds"] for s in rust["steps"] if s["step"] > 2]
        py_times = py["durations"][2:]
        rust_losses = [s["loss"] for s in rust["steps"]]
        loss_diff = max(abs(a - b) for a, b in zip(rust_losses, py["losses"]))
        if loss_diff > GATE_LOSS_ABS:
            raise RuntimeError(
                f"parity FAIL: max abs loss diff {loss_diff:.3e} > {GATE_LOSS_ABS:.1e}"
            )
        if py["weight_diff"] > GATE_WEIGHT_ABS:
            raise RuntimeError(
                f"parity FAIL: weight diff {py['weight_diff']:.3e} > {GATE_WEIGHT_ABS:.1e}"
            )
        rust_p50 = percentile(rust_times, 0.50)
        py_p50 = percentile(py_times, 0.50)
        pairs.append({
            "pair": pair,
            "rust_p50_ms": rust_p50 * 1e3,
            "py_p50_ms": py_p50 * 1e3,
            "ratio": rust_p50 / py_p50,
            "loss_diff": loss_diff,
            "weight_diff": py["weight_diff"],
            "rust_final_loss": rust_losses[-1],
            "py_final_loss": py["losses"][-1],
        })
        print(
            f"[{args.shape} w{args.window} pair {pair}] "
            f"rust p50 {rust_p50 * 1e3:.1f} ms vs pytorch p50 {py_p50 * 1e3:.1f} ms "
            f"ratio {pairs[-1]['ratio']:.3f} "
            f"(loss diff {loss_diff:.2e}, weight diff {py['weight_diff']:.2e})"
        )

    ratios = [p["ratio"] for p in pairs]
    result = {
        "preregistration": "docs/TRANSFORMER_BLOCK_AUDIT.md P4 section (2026-12-07)",
        "shape": args.shape,
        "window": args.window,
        "num_pairs": args.pairs,
        "steps_per_pair": args.steps,
        "token_budget": 1024,
        "seq_len": 128,
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu": platform.processor() or platform.machine(),
        "pinned_env": PINNED_ENV,
        "unset_env": UNSET_ENV,
        "pairs": pairs,
        "window_median_ratio": statistics.median(ratios),
        "aggregate_rust_p50_ms": percentile(
            [p["rust_p50_ms"] for p in pairs], 0.50),
        "max_loss_diff": max(p["loss_diff"] for p in pairs),
        "max_weight_diff": max(p["weight_diff"] for p in pairs),
    }
    out_path = workdir / f"p4_{args.shape}_w{args.window}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nwindow median ratio: {result['window_median_ratio']:.3f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
