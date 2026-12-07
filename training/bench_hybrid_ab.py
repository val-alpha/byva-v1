#!/usr/bin/env python3
"""EXPERIMENTAL A/B: hybrid optimizer mode (torch AdamW vs Rust AdamW).

Preregistered in docs/TRANSFORMER_BLOCK_AUDIT.md (P5 section, recorded
BEFORE the runs). Question: does the opt-in `--optimizer adamw-rust` mode
speed up the training step versus pure PyTorch under the same conditions
as P4 (5 CPU cores, torch 2.15.0+cpu)?

Per (shape, window): 5 interleaved pairs, pair = (torch 20 steps, hybrid 20
steps) on both TINY and SMALL (horizon set by P5 amendment 1 after the
preregistered 40-step TINY run hit fp32 trajectory decoherence; same
phenomenon and rationale as P4 amendment 1). Identical
init (single seeded model, state_dict copied into each arm), identical
deterministic cycling batches, identical fp32 math except the optimizer
update. Per-step wall = zero_grad + forward + backward + optimizer.step
(batch prep excluded, first 2 steps dropped as warmup), matching the P4
metric. Parity per pair: max abs per-step loss diff <= 5e-3 AND final max
abs weight diff <= 4e-3 (justified by the hybrid research plateau:
training/research/hybrid_adamw parity300 shows 3.64e-03 at 300 steps with
saturation; horizons here are 20-40 steps). A parity failure aborts.

The window statistic is the median of the pair ratios p50(hybrid)/p50(torch).
Disposition (preregistered): this is an experiment, not an adoption gate;
the default optimizer stays torch AdamW. The result is reported as-is.

Usage (from the repository root; torch + rustc required):

    python3 training/bench_hybrid_ab.py --shape tiny --window 1
    python3 training/bench_hybrid_ab.py --shape small --window 1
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

from bench_p4_headtohead_ab import SHAPES, ensure_shards  # noqa: E402
from parity_rust_ne2410 import encode_shards, make_windows  # noqa: E402
from rust_adamw import RustAdamW  # noqa: E402
from train import DecoderOnlyTransformer, ModelConfig  # noqa: E402

GATE_LOSS_ABS = 5e-3
GATE_WEIGHT_ABS = 4e-3
STEPS_PER_SHAPE = {"tiny": 20, "small": 20}


def make_config(shape: str) -> ModelConfig:
    dims = SHAPES[shape]
    return ModelConfig(
        vocab_size=32768,
        d_model=int(dims["d_model"]),
        n_layers=int(dims["layers"]),
        n_heads=int(dims["heads"]),
        ffn_hidden=int(dims["ffn"]),
        max_seq_len=128,
        tie_embeddings=True,
    )


def build_model(shape: str, init_state: dict) -> DecoderOnlyTransformer:
    model = DecoderOnlyTransformer(make_config(shape))
    model.load_state_dict(init_state)
    model.train()
    return model


def run_arm(arm: str, model: DecoderOnlyTransformer, windows: list[list[int]],
            steps: int, batch_size: int) -> dict:
    params = list(model.parameters())
    if arm == "hybrid":
        optimizer = RustAdamW(params, lr=1e-3)
    else:
        optimizer = torch.optim.AdamW(params, lr=1e-3)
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


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=sorted(SHAPES), required=True)
    parser.add_argument("--window", type=int, choices=(1, 2), required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--workdir", type=Path, default=None)
    args = parser.parse_args()

    steps = STEPS_PER_SHAPE[args.shape]
    workdir = args.workdir or (
        REPO_ROOT / "training" / "research" / "hybrid_mode"
        / f"work_{args.shape}_w{args.window}"
    )
    workdir.mkdir(parents=True, exist_ok=True)
    shards_dir = workdir.parent / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ensure_shards(shards_dir)

    tokens = encode_shards(shards_dir)
    windows, _ = make_windows(tokens, 128)
    batch_size = 1024 // 128

    torch.manual_seed(1)
    init_state = {
        name: tensor.clone()
        for name, tensor in DecoderOnlyTransformer(make_config(args.shape)).state_dict().items()
    }

    pairs = []
    for pair in range(1, args.pairs + 1):
        torch_model = build_model(args.shape, init_state)
        hybrid_model = build_model(args.shape, init_state)
        torch_arm = run_arm("pytorch", torch_model, windows, steps, batch_size)
        hybrid_arm = run_arm("hybrid", hybrid_model, windows, steps, batch_size)

        loss_diff = max(
            abs(a - b) for a, b in zip(torch_arm["losses"], hybrid_arm["losses"])
        )
        weight_diff = 0.0
        with torch.no_grad():
            for tensor_t, tensor_h in zip(
                torch_arm["model"].state_dict().values(),
                hybrid_arm["model"].state_dict().values(),
            ):
                weight_diff = max(weight_diff, (tensor_t - tensor_h).abs().max().item())
        if loss_diff > GATE_LOSS_ABS:
            raise RuntimeError(
                f"parity FAIL: max abs loss diff {loss_diff:.3e} > {GATE_LOSS_ABS:.1e}"
            )
        if weight_diff > GATE_WEIGHT_ABS:
            raise RuntimeError(
                f"parity FAIL: weight diff {weight_diff:.3e} > {GATE_WEIGHT_ABS:.1e}"
            )

        torch_p50 = percentile(torch_arm["durations"][2:], 0.50)
        hybrid_p50 = percentile(hybrid_arm["durations"][2:], 0.50)
        pairs.append({
            "pair": pair,
            "torch_p50_ms": torch_p50 * 1e3,
            "hybrid_p50_ms": hybrid_p50 * 1e3,
            "ratio": hybrid_p50 / torch_p50,
            "loss_diff": loss_diff,
            "weight_diff": weight_diff,
            "torch_final_loss": torch_arm["losses"][-1],
            "hybrid_final_loss": hybrid_arm["losses"][-1],
        })
        print(
            f"[{args.shape} w{args.window} pair {pair}] "
            f"torch p50 {torch_p50 * 1e3:.1f} ms vs hybrid p50 {hybrid_p50 * 1e3:.1f} ms "
            f"ratio {pairs[-1]['ratio']:.3f} "
            f"(loss diff {loss_diff:.2e}, weight diff {weight_diff:.2e})"
        )

    ratios = [p["ratio"] for p in pairs]
    result = {
        "experiment": "P5 hybrid optimizer mode A/B (EXPERIMENTAL, not an adoption)",
        "preregistration": "docs/TRANSFORMER_BLOCK_AUDIT.md P5 section (2026-12-07)",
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
    out_path = workdir / f"hybrid_{args.shape}_w{args.window}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nwindow median ratio: {result['window_median_ratio']:.3f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
