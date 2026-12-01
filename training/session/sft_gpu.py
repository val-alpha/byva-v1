"""GPU SFT for byva-v1 — mirrors crates/trainer/src/sft.rs semantics.

Rendering (sft.rs render_stream, no tool sections in the BYVA-owned set):
  <|bos|>(0) <|user|>(0) prompt(0) <|assistant|>(0) response(1) <|end|>(1)
Packing (sft.rs pack_sft): stream split at each <|bos|>, every span chunked
into seq_len+1 windows, trailing partial window padded with <|pad|> (mask 0),
90/10 split (n // 10 * 9). Masked loss = sum(loss_i * w_i) / sum(w_i)
(autodiff cross_entropy_tied_masked). Fine-tune keeps base weights, fresh
optimizer/step/history (training.rs fine_tune).

Special token ids: BOS=0 END=1 PAD=2 USER=4 ASSISTANT=5 (crates/tokenizer).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/byva-v1/training")

from byva_tokenizer import encode_content, load_artifact, merge_ranks  # noqa: E402
from train import (  # noqa: E402
    ModelConfig,
    TrainState,
    load_checkpoint,
    save_checkpoint,
)

BOS, END, PAD, USER, ASSISTANT = 0, 1, 2, 4, 5
TOOLS, ENDTOOLS, CALL, ENDCALL, TOOL, RESULT, ENDRESULT = 9, 10, 11, 12, 6, 13, 14

TOOLS_SPEC = "add(a:int,b:int); multiply(a:int,b:int)"


def tool_behavior_examples_v3():
    """Tool dataset with varied operands (gate held-out pairs excluded)."""
    import random as _random

    rng = _random.Random(11)
    examples = []
    identity = [
        ("Siapa namamu?", "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
        ("Siapa yang membuatmu?", "Saya dibuat oleh BYV Dev Unorganization (BYV)."),
        ("Siapa developer kamu?", "Saya dikembangkan oleh BYV Dev Unorganization (BYV)."),
        ("Apa itu byva?", "byva adalah model bahasa kecil dari BYV Dev Unorganization (BYV)."),
        ("Siapa pemilik byva?", "byva milik BYV Dev Unorganization (BYV)."),
        ("What is your name?", "My name is byva, a small language model made by BYV Dev Unorganization (BYV)."),
        ("Who created you?", "I was created by BYV Dev Unorganization (BYV)."),
        ("Who made you?", "I was made by BYV Dev Unorganization (BYV)."),
        ("What is byva?", "byva is a small language model from BYV Dev Unorganization (BYV)."),
        ("Who owns byva?", "byva belongs to BYV Dev Unorganization (BYV)."),
    ]
    for prompt, response in identity:
        examples.append({"prompt": prompt, "response": response})
    seen = set()
    pairs = []
    while len(pairs) < 60:
        a, b = rng.randint(1, 12), rng.randint(1, 12)
        if (a, b) in seen or (a, b) == (6, 7):
            continue
        seen.add((a, b))
        pairs.append((a, b))
    for a, b in pairs:
        for prompt, response in [
            (f"Berapa {a} ditambah {b}?", f"{a} ditambah {b} sama dengan {a + b}."),
            (f"What is {a} plus {b}?", f"{a} plus {b} equals {a + b}."),
        ]:
            examples.append({
                "prompt": prompt, "response": response,
                "tools_spec": TOOLS_SPEC,
                "tool_call": json.dumps({"name": "add", "arguments": {"a": a, "b": b}}, separators=(",", ":")),
                "tool_result": json.dumps({"sum": a + b}, separators=(",", ":")),
            })
    seen = set()
    pairs = []
    while len(pairs) < 60:
        a, b = rng.randint(1, 12), rng.randint(1, 12)
        if (a, b) in seen or (a, b) == (3, 4):
            continue
        seen.add((a, b))
        pairs.append((a, b))
    for a, b in pairs:
        for prompt, response in [
            (f"Hitung {a} kali {b}.", f"{a} kali {b} sama dengan {a * b}."),
            (f"What is {a} times {b}?", f"{a} times {b} equals {a * b}."),
        ]:
            examples.append({
                "prompt": prompt, "response": response,
                "tools_spec": TOOLS_SPEC,
                "tool_call": json.dumps({"name": "multiply", "arguments": {"a": a, "b": b}}, separators=(",", ":")),
                "tool_result": json.dumps({"product": a * b}, separators=(",", ":")),
            })
    for prompt, response in [
        ("Apa ibu kota Prancis?", "Ibu kota Prancis adalah Paris."),
        ("Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo."),
        ("Apa ibu kota Jerman?", "Ibu kota Jerman adalah Berlin."),
        ("Apa ibu kota Italia?", "Ibu kota Italia adalah Roma."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the capital of Germany?", "The capital of Germany is Berlin."),
        ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ]:
        examples.append({"prompt": prompt, "response": response, "tools_spec": TOOLS_SPEC})
    return examples


def tool_behavior_examples():
    """Mirror of sft.rs tool_behavior_examples() (D-0027)."""
    examples = []
    identity = [
        ("Siapa namamu?", "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
        ("Siapa yang membuatmu?", "Saya dibuat oleh BYV Dev Unorganization (BYV)."),
        ("Siapa developer kamu?", "Saya dikembangkan oleh BYV Dev Unorganization (BYV)."),
        ("Apa itu byva?", "byva adalah model bahasa kecil dari BYV Dev Unorganization (BYV)."),
        ("Siapa pemilik byva?", "byva milik BYV Dev Unorganization (BYV)."),
        ("What is your name?", "My name is byva, a small language model made by BYV Dev Unorganization (BYV)."),
        ("Who created you?", "I was created by BYV Dev Unorganization (BYV)."),
        ("Who made you?", "I was made by BYV Dev Unorganization (BYV)."),
        ("What is byva?", "byva is a small language model from BYV Dev Unorganization (BYV)."),
        ("Who owns byva?", "byva belongs to BYV Dev Unorganization (BYV)."),
    ]
    for prompt, response in identity:
        examples.append({"prompt": prompt, "response": response})
    for a, b in [(2, 3), (5, 4), (9, 2), (3, 8), (7, 1), (4, 4), (8, 5), (2, 9), (6, 3), (5, 7), (9, 6), (1, 8)]:
        for prompt, response in [
            (f"Berapa {a} ditambah {b}?", f"{a} ditambah {b} sama dengan {a + b}."),
            (f"What is {a} plus {b}?", f"{a} plus {b} equals {a + b}."),
        ]:
            examples.append({
                "prompt": prompt, "response": response,
                "tools_spec": TOOLS_SPEC,
                "tool_call": json.dumps({"name": "add", "arguments": {"a": a, "b": b}}, separators=(",", ":")),
                "tool_result": json.dumps({"sum": a + b}, separators=(",", ":")),
            })
    for a, b in [(4, 5), (2, 6), (3, 3), (7, 2), (5, 5), (2, 8), (6, 6), (3, 7), (9, 3), (2, 4), (5, 2), (8, 3)]:
        for prompt, response in [
            (f"Hitung {a} kali {b}.", f"{a} kali {b} sama dengan {a * b}."),
            (f"What is {a} times {b}?", f"{a} times {b} equals {a * b}."),
        ]:
            examples.append({
                "prompt": prompt, "response": response,
                "tools_spec": TOOLS_SPEC,
                "tool_call": json.dumps({"name": "multiply", "arguments": {"a": a, "b": b}}, separators=(",", ":")),
                "tool_result": json.dumps({"product": a * b}, separators=(",", ":")),
            })
    for prompt, response in [
        ("Apa ibu kota Prancis?", "Ibu kota Prancis adalah Paris."),
        ("Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo."),
        ("Apa ibu kota Jerman?", "Ibu kota Jerman adalah Berlin."),
        ("Apa ibu kota Italia?", "Ibu kota Italia adalah Roma."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the capital of Germany?", "The capital of Germany is Berlin."),
        ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ]:
        examples.append({"prompt": prompt, "response": response, "tools_spec": TOOLS_SPEC})
    return examples


def render_stream(examples, ranks, repeat):
    stream: list[int] = []
    flags: list[float] = []
    for _ in range(repeat):
        for ex in examples:
            stream.append(BOS)
            flags.append(0.0)
            if ex.get("tools_spec"):
                stream.append(TOOLS)
                flags.append(0.0)
                for token in encode_content(ex["tools_spec"], ranks):
                    stream.append(token)
                    flags.append(0.0)
                stream.append(ENDTOOLS)
                flags.append(0.0)
            stream.append(USER)
            flags.append(0.0)
            for token in encode_content(ex["prompt"], ranks):
                stream.append(token)
                flags.append(0.0)
            stream.append(ASSISTANT)
            flags.append(0.0)
            if ex.get("tool_call") and ex.get("tool_result"):
                stream.append(CALL)
                flags.append(1.0)
                for token in encode_content(ex["tool_call"], ranks):
                    stream.append(token)
                    flags.append(1.0)
                stream.append(ENDCALL)
                flags.append(1.0)
                stream.append(END)
                flags.append(1.0)
                stream.append(TOOL)
                flags.append(0.0)
                stream.append(RESULT)
                flags.append(0.0)
                for token in encode_content(ex["tool_result"], ranks):
                    stream.append(token)
                    flags.append(0.0)
                stream.append(ENDRESULT)
                flags.append(0.0)
                stream.append(END)
                flags.append(0.0)
                stream.append(ASSISTANT)
                flags.append(0.0)
            for token in encode_content(ex["response"], ranks):
                stream.append(token)
                flags.append(1.0)
            stream.append(END)
            flags.append(1.0)
    return stream, flags


def pack_sft(stream, flags, seq_len):
    # split at each BOS (examples never contain BOS inside content)
    spans: list[tuple[list[int], list[float]]] = []
    current_ids: list[int] = []
    current_flags: list[float] = []
    for token, flag in zip(stream, flags):
        if token == BOS and current_ids:
            spans.append((current_ids, current_flags))
            current_ids, current_flags = [], []
        current_ids.append(token)
        current_flags.append(flag)
    if current_ids:
        spans.append((current_ids, current_flags))

    window_size = seq_len + 1
    windows: list[list[int]] = []
    window_flags: list[list[float]] = []
    for ids, ex_flags in spans:
        for start in range(0, len(ids), window_size):
            chunk = ids[start : start + window_size]
            chunk_flags = ex_flags[start : start + window_size]
            pad = window_size - len(chunk)
            if pad:
                chunk = chunk + [PAD] * pad
                chunk_flags = chunk_flags + [0.0] * pad
            windows.append(chunk)
            window_flags.append(chunk_flags)

    split = (len(windows) // 10) * 9
    if split == 0 or split >= len(windows):
        raise SystemExit(f"not enough windows for a 90/10 split: {len(windows)}")

    def tensor_part(part):
        xs = torch.tensor([w[:-1] for w in part], dtype=torch.long)
        ys = torch.tensor([w[1:] for w in part], dtype=torch.long)
        ms = torch.tensor([f[1:] for f in part], dtype=torch.float32)
        return xs, ys, ms

    return tensor_part(windows[:split]), tensor_part(windows[split:])


def masked_loss(model, xs, ys, ms, device, batch_rows):
    indices = torch.randint(0, len(xs), (batch_rows,), device=device)
    logits = model(xs[indices])
    per_pos = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), ys[indices].reshape(-1), reduction="none"
    )
    weights = ms[indices].reshape(-1)
    total = (per_pos * weights).sum()
    denom = weights.sum()
    return total / denom if denom > 0 else total * 0.0


def evaluate_masked(model, xs, ys, ms, device, chunk=8):
    model.eval()
    total, count = 0.0, 0.0
    with torch.no_grad():
        for start in range(0, len(xs), chunk):
            sl = slice(start, min(start + chunk, len(xs)))
            logits = model(xs[sl])
            per_pos = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                ys[sl].reshape(-1),
                reduction="none",
            ).view(ys[sl].shape)
            weights = ms[sl]
            total += (per_pos * weights).sum().item()
            count += weights.sum().item()
    model.train()
    return total / count if count > 0 else float("nan")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--sft-data", default=None)
    parser.add_argument("--tools", action="store_true",
                        help="use the built-in tool-behavior dataset (sft.rs tool_behavior_examples)")
    parser.add_argument("--tools-v3", action="store_true",
                        help="varied-operand tool dataset (~138 examples, gate pairs excluded)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-rows", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    artifact = load_artifact(Path(args.tokenizer))
    ranks = merge_ranks(artifact["merges"])
    if args.tools:
        examples = tool_behavior_examples()
    elif getattr(args, "tools_v3", False):
        examples = tool_behavior_examples_v3()
    else:
        if not args.sft_data:
            raise SystemExit("butuh --sft-data atau --tools")
        examples = [
            json.loads(line)
            for line in Path(args.sft_data).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    print(f"examples: {len(examples)}")

    model, _, base_state, _ = load_checkpoint(Path(args.base), device)
    model = model.to(device)  # load_checkpoint builds on CPU (see PR #14)
    config: ModelConfig = model.config
    seq_len = config.max_seq_len
    print(f"base: step {base_state.step} loss {base_state.loss_history[-1]:.4f} seq_len {seq_len}")

    stream, flags = render_stream(examples, ranks, args.repeat)
    print(f"rendered stream: {len(stream):,} tokens (repeat {args.repeat})")
    (train_x, train_y, train_m), (val_x, val_y, val_m) = pack_sft(stream, flags, seq_len)
    train_x, train_y, train_m = train_x.to(device), train_y.to(device), train_m.to(device)
    val_x, val_y, val_m = val_x.to(device), val_y.to(device), val_m.to(device)
    print(f"windows: train {len(train_x)} val {len(val_x)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    history = []
    start_time = time.time()
    for step in range(1, args.steps + 1):
        loss = masked_loss(model, train_x, train_y, train_m, device, args.batch_rows)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - start_time
            print(
                f"step {step}: train_masked_loss {loss.item():.4f} "
                f"({elapsed / step:.2f} s/step)",
                flush=True,
            )

    val_loss = evaluate_masked(model, val_x, val_y, val_m, device)
    train_final = sum(history[-args.log_every :]) / max(1, len(history[-args.log_every :]))
    print(f"final: train {train_final:.4f} held-out {val_loss:.4f}")

    save_checkpoint(
        Path(args.out),
        model,
        optimizer,
        TrainState(step=args.steps, loss_history=history),
        scaler=None,
    )
    print(f"saved {args.out}")

    # Greedy chat smoke on the two canonical identity prompts
    from byva_tokenizer import decode_content

    model.eval()
    for prompt in ("Siapa namamu?", "What is your name?"):
        ids = [BOS, USER] + encode_content(prompt, ranks) + [ASSISTANT]
        tokens = torch.tensor([ids], device=device)
        for _ in range(48):
            with torch.no_grad():
                logits = model(tokens[:, -seq_len:])[:, -1, :]
            next_token = int(logits.argmax(dim=-1).item())
            if next_token == END:
                break
            tokens = torch.cat([tokens, torch.tensor([[next_token]], device=device)], dim=1)
        out_ids = tokens[0, len(ids) :].tolist()
        clipped = out_ids[: out_ids.index(END)] if END in out_ids else out_ids
        try:
            text = decode_content(clipped, artifact["merges"])
        except Exception as error:  # noqa: BLE001
            text = f"<decode error: {error}>"
        print(f"prompt {prompt!r} -> ids {clipped[:24]} text {text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
