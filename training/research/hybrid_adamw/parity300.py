#!/usr/bin/env python3
"""Long-horizon parity: pure torch vs hybrid (Rust AdamW) over 300 steps.

Same model/batch/init as bench_hybrid.py. Both arms use the SAME deterministic
batch every step, so trajectories are directly comparable. We track:
  - loss_torch / loss_hybrid every 25 steps
  - max abs param diff every 50 steps

Recorded output: parity300.log (300 steps, single deterministic batch —
memorization regime; see README.md caveats).
"""
import ctypes
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(1)

D, L, H, FFN, VOCAB, SEQ = 256, 4, 8, 1024, 32768, 128
BATCH = 8
LR, WD, B1, B2, EPS = 1e-3, 0.01, 0.9, 0.999, 1e-8
STEPS = 300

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
        return F.linear(x, self.tok.weight)


gen = torch.Generator().manual_seed(1)
idx = torch.randint(31, VOCAB, (BATCH, SEQ), generator=gen)
targets = torch.randint(31, VOCAB, (BATCH, SEQ), generator=gen)

torch.manual_seed(123)
base = {k: v.clone() for k, v in Tiny().state_dict().items()}

# --- arm: pure torch ---
m_t = Tiny(); m_t.load_state_dict(base)
opt = torch.optim.AdamW(m_t.parameters(), lr=LR, weight_decay=WD)

# --- arm: hybrid ---
m_h = Tiny(); m_h.load_state_dict(base)
state = {n: (torch.zeros_like(p), torch.zeros_like(p)) for n, p in m_h.named_parameters()}

def fwd_loss(model):
    logits = model(idx)
    return F.cross_entropy(logits.view(-1, VOCAB).float(), targets.view(-1))

log = open("parity300.log", "w", buffering=1)
t0 = time.perf_counter()
for n in range(1, STEPS + 1):
    opt.zero_grad(set_to_none=True)
    lt = fwd_loss(m_t)
    lt.backward()
    opt.step()

    lh = fwd_loss(m_h)
    lh.backward()
    for name, p in m_h.named_parameters():
        g = p.grad.contiguous()
        m, v = state[name]
        lib.adamw_f32(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(),
                      p.numel(), LR, B1, B2, EPS, WD, float(n))
    m_h.zero_grad(set_to_none=True)

    if n % 25 == 0:
        log.write(f"step {n:4d}  loss_torch={lt.item():.6f}  loss_hybrid={lh.item():.6f}  "
                  f"loss_diff={abs(lt.item()-lh.item()):.3e}\n")
    if n % 50 == 0:
        md = 0.0
        pmax = 1e-30
        for (_, p1), (_, p2) in zip(m_t.named_parameters(), m_h.named_parameters()):
            md = max(md, (p1 - p2).abs().max().item())
            pmax = max(pmax, p1.abs().max().item())
        log.write(f"step {n:4d}  MAX_PARAM_DIFF={md:.3e}  rel={md / pmax:.3e}\n")
    if n % 25 == 0:
        el = time.perf_counter() - t0
        log.write(f"  [elapsed {el:.0f}s, {(STEPS-n)*el/n/60:.1f} min left]\n")

md = 0.0
for (_, p1), (_, p2) in zip(m_t.named_parameters(), m_h.named_parameters()):
    md = max(md, (p1 - p2).abs().max().item())
log.write(f"FINAL step {STEPS}: max_param_diff={md:.3e}\n")
log.write("DONE\n")
log.close()
print("done")
