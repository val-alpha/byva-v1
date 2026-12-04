#!/usr/bin/env python3
"""Hybrid experiment: PyTorch winning parts (GEMMs via MKL, autograd, CE) +
Rust winning part (AdamW) called via ctypes on torch tensor memory.

Arms (same model, shapes, batch, deterministic):
  pure-torch : torch.optim.AdamW (foreach) everything
  hybrid     : torch forward/backward/cross_entropy + Rust AdamW (ctypes)

Also: 3-step parity check (hybrid vs pure torch must match ~1e-4 rounding),
then interleaved timing rounds.

Model/protocol follows the R4 parity config (D-0022): d256/4L/8h, ffn 1024,
vocab 32768, seq 128, batch 8 (= 1024 token budget).

Requires the shared library built first:
  rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native \
      -o libadamw_rust.so adamw_rust.rs
"""
import ctypes
import time
import statistics
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(1)

D, L, H, FFN, VOCAB, SEQ = 256, 4, 8, 1024, 32768, 128
BATCH = 8  # 8 x 128 = 1024 tokens (parity R4 protocol)
LR, WD, B1, B2, EPS = 1e-3, 0.01, 0.9, 0.999, 1e-8

lib = ctypes.CDLL("libadamw_rust.so")
lib.adamw_f32.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] + [ctypes.c_double] * 6
lib.adamw_f32.restype = None


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D)
        self.fc1 = nn.Linear(D, FFN)
        self.fc2 = nn.Linear(FFN, D)

    def forward(self, x):
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        B, T, _ = q.shape
        q = q.view(B, T, H, D // H).transpose(1, 2)
        k = k.view(B, T, H, D // H).transpose(1, 2)
        v = v.view(B, T, H, D // H).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(att)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(SEQ, D)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.lnf = nn.LayerNorm(D)

    def forward(self, idx):
        x = self.tok(idx) + self.pos.weight[None, : idx.shape[1], :]
        for b in self.blocks:
            x = b(x)
        x = self.lnf(x)
        return F.linear(x, self.tok.weight)  # tied


gen = torch.Generator().manual_seed(1)
idx = torch.randint(31, VOCAB, (BATCH, SEQ), generator=gen)
targets = torch.randint(31, VOCAB, (BATCH, SEQ), generator=gen)


def fwd_bwd(model):
    logits = model(idx)
    loss = F.cross_entropy(logits.view(-1, VOCAB).float(), targets.view(-1))
    loss.backward()
    return loss


def rust_adamw(model, state, step):
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.contiguous()
        m, v = state[name]
        lib.adamw_f32(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(),
                      p.numel(), LR, B1, B2, EPS, WD, step)


def make_arm(kind, base):
    model = Tiny()
    model.load_state_dict(base)
    if kind == "torch":
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        def step_fn(n):
            opt.zero_grad(set_to_none=True)
            loss = fwd_bwd(model)
            opt.step()
            return loss
        return model, step_fn
    state = {n: (torch.zeros_like(p), torch.zeros_like(p))
             for n, p in model.named_parameters()}
    def step_fn(n):
        loss = fwd_bwd(model)
        rust_adamw(model, state, n)
        model.zero_grad(set_to_none=True)
        return loss
    return model, step_fn


# ---------- 1) numeric parity: 3 steps hybrid vs pure torch ----------
torch.manual_seed(123)
base = Tiny().state_dict()
m_torch, fn_torch = make_arm("torch", base)
m_hyb, fn_hyb = make_arm("hybrid", base)
for n in range(1, 4):
    lt = fn_torch(n)
    lh = fn_hyb(n)
max_diff = 0.0
for (n1, p1), (n2, p2) in zip(m_torch.named_parameters(), m_hyb.named_parameters()):
    assert n1 == n2
    max_diff = max(max_diff, (p1 - p2).abs().max().item())
print(f"[parity 3 steps] loss torch={lt.item():.6f} hybrid={lh.item():.6f} "
      f"max_param_diff={max_diff:.3e}")

# ---------- 2) interleaved timing ----------
ROUNDS, WARM, REPS = 2, 2, 6
res = {"torch": [], "hybrid": []}
for r in range(ROUNDS):
    for kind, (model, fn) in [("torch", (m_torch, fn_torch)), ("hybrid", (m_hyb, fn_hyb))]:
        for _ in range(WARM):
            fn(1)
        ts = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            fn(1)
            ts.append((time.perf_counter() - t0) * 1000)
        res[kind].extend(ts)
        print(f"[round {r+1}] {kind:7s} p50={statistics.median(ts):8.1f} ms")

print("=== RESULT (all rounds pooled) ===")
for kind in ("torch", "hybrid"):
    ts = res[kind]
    print(f"{kind:7s} p50={statistics.median(ts):8.1f} ms  "
          f"min={min(ts):8.1f} ms  n={len(ts)}")
t, h = statistics.median(res["torch"]), statistics.median(res["hybrid"])
print(f"hybrid vs pure torch: {t - h:+.1f} ms/step ({(t - h) / t * 100:+.1f}%)")
