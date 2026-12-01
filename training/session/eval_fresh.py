"""Diagnostik gap val: eval loss pada dokumen SEGAR (doc-level generalization)
vs val split (window held-out dari dokumen yang dilihat training).

Usage: python3 eval_fresh.py --ckpt <ckpt.pt> [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/byva-v1/training")
from byva_tokenizer import encode_content, load_artifact, merge_ranks  # noqa: E402
from train import load_checkpoint  # noqa: E402

SEQ = 1024


def make_windows(stream, seq_len):
    usable = len(stream) - (len(stream) % (seq_len + 1))
    windows = [
        stream[start : start + seq_len + 1]
        for start in range(0, usable, seq_len + 1)
    ]
    xs = torch.tensor([w[:-1] for w in windows], dtype=torch.long)
    ys = torch.tensor([w[1:] for w in windows], dtype=torch.long)
    return xs, ys


@torch.no_grad()
def eval_loss(model, xs, ys, device, chunk=8):
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(xs), chunk):
        sl = slice(start, min(start + chunk, len(xs)))
        logits = model(xs[sl].to(device))
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), ys[sl].reshape(-1).to(device),
            reduction="sum",
        )
        total += loss.item()
        count += ys[sl].numel()
    model.train()
    return total / count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fresh", default="/tmp/byva_sft_v1/fresh_docs.jsonl")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _, state, _ = load_checkpoint(Path(args.ckpt), device)
    model = model.to(device)

    artifact = load_artifact(Path("/content/byva-v1/artifacts/tokenizer/byva-tokenizer-v1.json"))
    ranks = merge_ranks(artifact["merges"])

    docs = [
        json.loads(line)
        for line in Path(args.fresh).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stream: list[int] = []
    for doc in docs:
        stream.extend(encode_content(doc["text"], ranks))
    print(f"fresh docs: {len(docs)}, tokens: {len(stream):,}")
    xs, ys = make_windows(stream, SEQ)
    fresh_loss = eval_loss(model, xs, ys, device)
    print(f"FRESH-docs loss ({len(xs)} windows): {fresh_loss:.4f}")

    # reference: the training run's val split loss was 5.8427 (@10,000 steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
