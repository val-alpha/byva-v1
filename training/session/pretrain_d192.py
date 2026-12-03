"""Non-frozen-config pretraining driver (d192/6L), mirrors training/train.py.

Recreated from the 2026-12-01 Colab session driver (lost with the runtime;
checkpoint `ckpt-d192-6l-final-10k.pt` in the user's Drive records the exact
config). The frozen configs in train.py (tiny/small) are untouched; this
driver only adds one extra capacity point used by docs/SCALING_DATA.md.

Config (read back from the completed checkpoint):
    vocab_size=32768, d_model=192, n_layers=6, n_heads=8, ffn_hidden=768,
    max_seq_len=1024, tie_embeddings=True  (9,147,264 params)

Usage (from the repo root, same conventions as train.py):
    python3 training/session/pretrain_d192.py \
        --shards /content/byva-work/shards \
        --tokenizer artifacts/tokenizer/byva-tokenizer-v1.json \
        --device cuda --fp16 --batch-size 8 --steps 10000 \
        --checkpoint /content/byva-work/ckpt/ckpt-d192-6l.pt \
        --token-cache /content/byva-work/cache/tokens-d192.pt
Resume: add --resume; `--steps` counts ADDITIONAL steps from the checkpoint
(range(start, start+steps)), same semantics as train.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train as train_module  # noqa: E402
from train import ModelConfig, make_sequences  # noqa: E402
from byva_tokenizer import load_artifact  # noqa: E402

D192_CONFIG = ModelConfig(
    vocab_size=32768,
    d_model=192,
    n_layers=6,
    n_heads=8,
    ffn_hidden=768,
    max_seq_len=1024,
    tie_embeddings=True,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=50,
                        help="steps between val evals; each eval sweeps the full val split, so on large corpora use 500+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--token-cache",
        type=Path,
        default=None,
        help="token stream cache; reused when shard manifest + tokenizer are unchanged",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.fp16 and device.type != "cuda":
        raise SystemExit("--fp16 requires --device cuda")
    D192_CONFIG.validate()
    print(f"d192 config params: {D192_CONFIG.parameter_count():,}")

    artifact = None
    if args.tokenizer is not None:
        artifact = load_artifact(args.tokenizer)
        if artifact["vocab_size"] != D192_CONFIG.vocab_size:
            raise SystemExit(
                f"tokenizer vocab_size {artifact['vocab_size']} != "
                f"{D192_CONFIG.vocab_size}"
            )

    texts = train_module.load_shard_texts(args.shards)
    fingerprint = train_module.token_cache_fingerprint(args.shards, args.tokenizer)
    stream = None
    if args.token_cache is not None:
        stream = train_module.load_token_cache(args.token_cache, fingerprint)
        if stream is not None:
            print(f"[token-cache] reused {len(stream):,} ids from {args.token_cache}")
    if stream is None:
        stream = (
            train_module.bpe_token_stream(texts, artifact)
            if artifact is not None
            else train_module.byte_token_stream(texts)
        )
        if args.token_cache is not None:
            train_module.save_token_cache(args.token_cache, stream, fingerprint)
            print(f"[token-cache] saved {len(stream):,} ids to {args.token_cache}")

    train_x, train_y, val_x, val_y = make_sequences(stream, args.seq_len)
    model, state = train_module.train(
        D192_CONFIG,
        train_x,
        train_y,
        val_x,
        val_y,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        log_every=args.log_every,
        checkpoint_path=args.checkpoint,
        checkpoint_every=200,
        resume=args.resume,
        generator_seed=args.seed,
        device=device,
        use_fp16=args.fp16,
        grad_accum=args.grad_accum,
    )
    if args.checkpoint is not None and not Path(args.checkpoint).exists():
        raise SystemExit(f"expected final checkpoint at {args.checkpoint}")
    print(f"loss {state.loss_history[0]:.4f} -> {state.loss_history[-1]:.4f} over {state.step} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
