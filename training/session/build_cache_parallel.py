"""Parallel token-cache builder (phase-4 corpus, 2 workers).

Reconstructed 2026-12-02 after the Colab runtime that held the original
`build_cache_parallel.py` was lost. Pre-encodes a shard directory into the
`--token-cache` payload consumed by `training/train.py` and
`training/session/pretrain_d192.py`, so the (slow) BPE pass runs once
instead of inside every training launch.

The payload is byte-compatible with `train.py.save_token_cache`:
    {"format": "byva-token-stream-v1",
     "fingerprint": json.dumps({"format", "manifest": sha256(manifest.json),
                                "tokenizer": sha256(artifact)}, sort_keys=True),
     "stream": torch.int32 tensor}
The fingerprint helpers are imported from train.py itself (not re-implemented),
so format drift is impossible by construction.

On a fingerprint mismatch with an existing cache the cache is rebuilt
(never silently reused).

Usage (Colab, run from the repo root):
    python3 training/session/build_cache_parallel.py \
        --shards /content/byva-work/shards4 \
        --tokenizer artifacts/tokenizer/byva-tokenizer-v1.json \
        --out /content/byva-work/cache/tokens-phase4.pt \
        --workers 2
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train as train_module  # noqa: E402
from byva_tokenizer import encode_content, load_artifact, merge_ranks  # noqa: E402

_TOKENIZER_PATH: str | None = None


def _log(msg: str) -> None:
    print(f"[build-cache {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _worker_encode(shard_path: str) -> list[int]:
    """Encodes one shard file; runs in a worker process (fork)."""
    artifact = load_artifact(Path(_TOKENIZER_PATH)) if _TOKENIZER_PATH else None
    import json  # noqa: PLC0415

    stream: list[int] = []
    with Path(shard_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)["text"]
            if artifact is not None:
                stream.extend(encode_content(text, _ranks(artifact)))
            else:
                stream.extend(text.encode("utf-8"))
    return stream


_RANKS: dict[tuple[int, int], int] | None = None


def _ranks(artifact: dict) -> dict[tuple[int, int], int]:
    global _RANKS
    if _RANKS is None:
        _RANKS = merge_ranks(artifact["merges"])
    return _RANKS


def _init_worker(tokenizer: str | None) -> None:
    global _TOKENIZER_PATH
    _TOKENIZER_PATH = tokenizer


def encode_parallel(shard_paths: list[Path], tokenizer: str | None, workers: int) -> list[int]:
    """Encodes shards in parallel; shard order is preserved (concatenation order)."""
    if workers <= 1 or len(shard_paths) < 2:
        return [sid for shard in shard_paths for sid in _worker_encode(str(shard))]
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(tokenizer,)) as pool:
        per_shard = pool.map(_worker_encode, [str(shard) for shard in shard_paths])
    return [sid for shard in per_shard for sid in shard]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--force", action="store_true",
        help="rebuild even when the existing cache fingerprint matches",
    )
    args = parser.parse_args()

    fingerprint = train_module.token_cache_fingerprint(args.shards, args.tokenizer)
    _log(f"fingerprint {fingerprint}")
    if not args.force and args.out.exists():
        try:
            payload = torch.load(args.out, map_location="cpu", weights_only=False)
            if payload.get("fingerprint") == fingerprint:
                _log(f"cache already current: {args.out} ({len(payload['stream']):,} ids); "
                     "nothing to do (use --force to rebuild)")
                return 0
            _log("fingerprint drift on existing cache -> rebuilding")
        except Exception as exc:  # corrupted cache: rebuild
            _log(f"existing cache unreadable ({type(exc).__name__}: {exc}) -> rebuilding")

    shard_paths = sorted(args.shards.glob("shard-*.jsonl"))
    if not shard_paths:
        raise SystemExit(f"no shard-*.jsonl files in {args.shards}")
    if args.tokenizer is not None:
        artifact = load_artifact(args.tokenizer)
        _log(f"tokenizer vocab {artifact['vocab_size']}, "
             f"{len(shard_paths)} shards, workers {args.workers}")

    start = time.monotonic()
    stream = encode_parallel(shard_paths, str(args.tokenizer) if args.tokenizer else None,
                             args.workers)
    _log(f"encoded {len(stream):,} ids in {time.monotonic() - start:.0f}s")

    # Save through train.py's own writer: atomic .pt.tmp -> rename, int32 stream.
    train_module.save_token_cache(args.out, stream, fingerprint)
    size_mb = args.out.stat().st_size / (1 << 20)
    _log(f"saved {args.out} ({size_mb:.1f} MB, fingerprint current)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
