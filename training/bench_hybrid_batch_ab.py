#!/usr/bin/env python3
"""EXPERIMENTAL A/B: batched Rust AdamW update vs the P5 per-tensor mode.

Preregistered in docs/TRANSFORMER_BLOCK_AUDIT.md (P6 section, recorded
BEFORE the runs). Question: does issuing ONE kernel call per step (entry
adamw_f32_batch over all tensors) speed up the P5 hybrid mode further,
which currently pays one ctypes call (and its spawn tax) per tensor?

Arms: `hybrid` (P5 RustAdamW, one call per tensor, baseline) vs
`hybrid-batch` (RustAdamW batched=True). Same protocol as P5: 5
interleaved pairs x 2 windows per shape on TINY and SMALL, 20 steps/pair
(horizon from P5 amendment 1), identical init (single seeded state_dict
copied into each arm), identical deterministic cycling batches (1024
token budget, seq 128, batch 8), fp32 both arms, per-step wall =
zero_grad + forward + backward + optimizer.step (batch prep excluded,
first 2 steps dropped as warmup). Parity per pair: max abs per-step loss
diff <= 5e-3 AND final max abs weight diff <= 4e-3 (P5 gates, kept as a
safety net; both arms share the same Rust math, so much tighter diffs are
expected). A parity failure aborts.

The window statistic is the median of the pair ratios
p50(hybrid-batch)/p50(hybrid). Disposition (preregistered): this is an
experiment, not an adoption gate; both existing defaults stay unchanged.
The result is reported as-is.

Usage (from the repository root; torch + rustc required):

    python3 training/bench_hybrid_batch_ab.py --shape tiny --window 1
    python3 training/bench_hybrid_batch_ab.py --shape small --window 1
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from bench_hybrid_ab import (  # noqa: E402
    GATE_LOSS_ABS,
    GATE_WEIGHT_ABS,
    STEPS_PER_SHAPE,
    build_model,
    make_config,
    percentile,
)
from bench_p4_headtohead_ab import SHAPES, ensure_shards  # noqa: E402
from parity_rust_ne2410 import encode_shards, make_windows  # noqa: E402
from rust_adamw import RustAdamW  # noqa: E402
from train import DecoderOnlyTransformer  # noqa: E402

SHARDS_DIR = REPO_ROOT / "training" / "research" / "hybrid_mode" / "shards"


def run_arm(arm: str, model, windows: list[list[int]], steps: int,
            batch_size: int) -> dict:
    params = list(model.parameters())
    if arm == "hybrid":
        optimizer = RustAdamW(params, lr=1e-3)
    else:
        optimizer = RustAdamW(params, lr=1e-3, batched=True)
    cursor, count = 0, len(windows)
    durations: list[float] = []
    losses: list[float] = []
    for _ in range(steps):
        rows = [(cursor + offset) % count for offset in range(batch_size)]
        batch_x = torch.tensor([windows[row][:128] for row in rows], dtype=torch.long)
        batch_y = torch.tensor([windows[row][1:] for row in rows], dtype=torch.long)
        cursor = (cursor + batch_size) % count
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch_y.reshape(-1))
        loss.backward()
        optimizer.step()
        durations.append(time.perf_counter() - started)
        losses.append(loss.item())
    return {"durations": durations, "losses": losses, "model": model}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=sorted(SHAPES), required=True)
    parser.add_argument("--window", type=int, choices=(1, 2), required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args()

    steps = STEPS_PER_SHAPE[args.shape]
    workdir = args.workdir or (
        REPO_ROOT / "training" / "research" / "hybrid_batch"
        / f"work_{args.shape}_w{args.window}"
    )
    workdir.mkdir(parents=True, exist_ok=True)
    ensure_shards(SHARDS_DIR)

    tokens = encode_shards(SHARDS_DIR)
    windows, _ = make_windows(tokens, 128)
    batch_size = 1024 // 128

    torch.manual_seed(1)
    init_state = {
        name: tensor.clone()
        for name, tensor in DecoderOnlyTransformer(make_config(args.shape)).state_dict().items()
    }

    pairs = []
    for pair in range(1, args.pairs + 1):
        baseline_model = build_model(args.shape, init_state)
        batch_model = build_model(args.shape, init_state)
        baseline_arm = run_arm("hybrid", baseline_model, windows, steps, batch_size)
        batch_arm = run_arm("hybrid-batch", batch_model, windows, steps, batch_size)

        loss_diff = max(
            abs(a - b) for a, b in zip(baseline_arm["losses"], batch_arm["losses"])
        )
        weight_diff = 0.0
        with torch.no_grad():
            for tensor_b, tensor_h in zip(
                baseline_arm["model"].state_dict().values(),
                batch_arm["model"].state_dict().values(),
            ):
                weight_diff = max(weight_diff, (tensor_b - tensor_h).abs().max().item())
        if loss_diff > GATE_LOSS_ABS:
            raise RuntimeError(
                f"parity FAIL: max abs loss diff {loss_diff:.3e} > {GATE_LOSS_ABS:.1e}"
            )
        if weight_diff > GATE_WEIGHT_ABS:
            raise RuntimeError(
                f"parity FAIL: weight diff {weight_diff:.3e} > {GATE_WEIGHT_ABS:.1e}"
            )

        baseline_p50 = percentile(baseline_arm["durations"][2:], 0.50)
        batch_p50 = percentile(batch_arm["durations"][2:], 0.50)
        pairs.append({
            "pair": pair,
            "hybrid_p50_ms": baseline_p50 * 1e3,
            "hybrid_batch_p50_ms": batch_p50 * 1e3,
            "ratio": batch_p50 / baseline_p50,
            "loss_diff": loss_diff,
            "weight_diff": weight_diff,
            "hybrid_final_loss": baseline_arm["losses"][-1],
            "hybrid_batch_final_loss": batch_arm["losses"][-1],
        })
        print(
            f"[{args.shape} w{args.window} pair {pair}] "
            f"hybrid p50 {baseline_p50 * 1e3:.1f} ms vs hybrid-batch p50 "
            f"{batch_p50 * 1e3:.1f} ms ratio {pairs[-1]['ratio']:.3f} "
            f"(loss diff {loss_diff:.2e}, weight diff {weight_diff:.2e})"
        )

    ratios = [p["ratio"] for p in pairs]
    result = {
        "experiment": "P6 batched Rust AdamW update A/B (EXPERIMENTAL, not an adoption)",
        "preregistration": "docs/TRANSFORMER_BLOCK_AUDIT.md P6 section (2026-12-07)",
        "shape": args.shape,
        "window": args.window,
        "num_pairs": args.pairs,
        "steps_per_pair": steps,
        "seq_len": 128,
        "token_budget": 1024,
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu": platform.processor() or platform.machine(),
        "pairs": pairs,
        "window_median_ratio": statistics.median(ratios),
        "max_loss_diff": max(p["loss_diff"] for p in pairs),
        "max_weight_diff": max(p["weight_diff"] for p in pairs),
    }
    out_path = workdir / f"hybrid_batch_{args.shape}_w{args.window}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nwindow median ratio: {result['window_median_ratio']:.3f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
