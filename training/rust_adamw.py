"""Rust AdamW optimizer backend (EXPERIMENTAL, opt-in only).

Hybrid mode for the PyTorch training loop: torch keeps the GEMMs, autograd,
and cross-entropy (its measured strength), while a standalone Rust kernel
(`training/rust_ops/adamw_rust.rs`, compiled on demand as a cdylib) performs
the AdamW update in place directly on torch tensor memory (zero copy, via
data_ptr). Update math matches torch.optim.AdamW; parity evidence:
training/research/hybrid_adamw (3-step diff 1.46e-04; 300-step plateau
3.64e-03 rel 6.6e-04, no divergence).

This is NOT an adopted default and carries no D-record: the default optimizer
in training/train.py stays torch AdamW; use --optimizer adamw-rust to opt in.
Limitations: CPU tensors only, fp32 only, no fp16/GradScaler scaling.

P6 batched variant (EXPERIMENT ONLY, same frame): pass batched=True (or
--optimizer adamw-rust-batch) to issue ONE kernel call per step over all
tensors (entry adamw_f32_batch) instead of one call per tensor. Per-element
math is unchanged, so the batched path is required to stay bit-identical to
the per-tensor path (unit-test enforced).
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = REPO_ROOT / "training" / "rust_ops" / "adamw_rust.rs"
LIB_PATH = REPO_ROOT / "training" / "rust_ops" / "libadamw_rust.so"


def build_library() -> Path:
    """Compiles the cdylib once per checkout; reuses the existing .so."""
    if LIB_PATH.exists():
        return LIB_PATH
    rustc = shutil.which("rustc")
    if rustc is None:
        raise RuntimeError(
            "rustc not found: install a Rust toolchain or use --optimizer adamw"
        )
    SRC_PATH.parent.mkdir(parents=True, exist_ok=True)
    with_native = [
        rustc, "--crate-type=cdylib", "-C", "opt-level=3",
        "-C", "target-cpu=native", "-o", str(LIB_PATH), str(SRC_PATH),
    ]
    result = subprocess.run(with_native, capture_output=True, text=True)
    if result.returncode != 0:
        subprocess.run(
            [rustc, "--crate-type=cdylib", "-C", "opt-level=3",
             "-o", str(LIB_PATH), str(SRC_PATH)],
            check=True, capture_output=True, text=True,
        )
    return LIB_PATH


class RustAdamW:
    """torch.optim.AdamW-compatible AdamW backed by the Rust cdylib kernel."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01,
                 batched: bool = False):
        library = ctypes.CDLL(str(build_library()))
        library.adamw_f32.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_size_t]
            + [ctypes.c_double] * 6 + [ctypes.c_size_t]
        )
        library.adamw_f32.restype = None
        library.adamw_f32_batch.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_size_t]
            + [ctypes.c_double] * 6 + [ctypes.c_size_t]
        )
        library.adamw_f32_batch.restype = None
        self._lib = library
        self.batched = batched
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.betas = tuple(betas)
        self.eps = eps
        self.weight_decay = weight_decay
        self.param_groups = [{
            "lr": lr, "betas": tuple(betas), "eps": eps,
            "weight_decay": weight_decay,
            "params": list(range(len(self.params))),
        }]
        self.state = {
            index: {
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
                "step": 0,
            }
            for index, p in enumerate(self.params)
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        active = [
            (index, p) for index, p in enumerate(self.params) if p.grad is not None
        ]
        if not active:
            return
        for index, _ in active:
            self.state[index]["step"] += 1
        if not self.batched:
            for index, p in active:
                entry = self.state[index]
                self._lib.adamw_f32(
                    p.data_ptr(), p.grad.data_ptr(),
                    entry["exp_avg"].data_ptr(), entry["exp_avg_sq"].data_ptr(),
                    p.numel(),
                    self.lr, self.betas[0], self.betas[1],
                    self.eps, self.weight_decay,
                    float(entry["step"]), 0,
                )
            return
        groups: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for index, p in active:
            groups.setdefault(self.state[index]["step"], []).append((index, p))
        for step, members in groups.items():
            count = len(members)
            p_array = (ctypes.c_void_p * count)(*(p.data_ptr() for _, p in members))
            g_array = (ctypes.c_void_p * count)(*(p.grad.data_ptr() for _, p in members))
            m_array = (ctypes.c_void_p * count)(
                *(self.state[index]["exp_avg"].data_ptr() for index, _ in members)
            )
            v_array = (ctypes.c_void_p * count)(
                *(self.state[index]["exp_avg_sq"].data_ptr() for index, _ in members)
            )
            sizes = (ctypes.c_size_t * count)(*(p.numel() for _, p in members))
            self._lib.adamw_f32_batch(
                ctypes.cast(p_array, ctypes.c_void_p),
                ctypes.cast(g_array, ctypes.c_void_p),
                ctypes.cast(m_array, ctypes.c_void_p),
                ctypes.cast(v_array, ctypes.c_void_p),
                ctypes.cast(sizes, ctypes.c_void_p),
                count,
                self.lr, self.betas[0], self.betas[1],
                self.eps, self.weight_decay,
                float(step), 0,
            )

    def state_dict(self) -> dict:
        return {
            "state": {
                index: {
                    "step": torch.tensor(float(entry["step"])),
                    "exp_avg": entry["exp_avg"].detach().clone(),
                    "exp_avg_sq": entry["exp_avg_sq"].detach().clone(),
                }
                for index, entry in self.state.items()
            },
            "param_groups": [dict(group) for group in self.param_groups],
        }

    def load_state_dict(self, state_dict: dict) -> None:
        for key, entry in state_dict["state"].items():
            stored = self.state[int(key)]
            raw_step = entry["step"]
            stored["step"] = int(raw_step.item()) if torch.is_tensor(raw_step) else int(raw_step)
            stored["exp_avg"] = entry["exp_avg"].detach().clone().float()
            stored["exp_avg_sq"] = entry["exp_avg_sq"].detach().clone().float()
        if state_dict.get("param_groups"):
            group = state_dict["param_groups"][0]
            self.lr = float(group.get("lr", self.lr))
            self.param_groups[0]["lr"] = self.lr
