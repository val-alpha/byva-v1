"""Tests for the EXPERIMENTAL rust AdamW backend (training/rust_adamw.py).

Skipped when PyTorch is not installed (data-pipeline CI job) or when no
rustc toolchain is available (the cdylib cannot be built); CI installs
Rust so the tests run there.
"""

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import torch

    from rust_adamw import RustAdamW, build_library
    from train import ModelConfig, load_checkpoint, train

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

RUSTC_AVAILABLE = shutil.which("rustc") is not None


@unittest.skipUnless(
    TORCH_AVAILABLE and RUSTC_AVAILABLE, "torch or rustc toolchain not available"
)
class TestRustAdamWKernel(unittest.TestCase):
    def test_build_library_produces_so(self):
        path = build_library()
        self.assertTrue(path.exists())

    def test_update_matches_torch_adamw(self):
        torch.manual_seed(7)
        weights = [torch.randn(48, 32), torch.randn(32), torch.randn(16, 48)]
        torch_params = [w.detach().clone().requires_grad_(True) for w in weights]
        rust_params = [w.detach().clone().requires_grad_(True) for w in weights]
        torch_opt = torch.optim.AdamW(torch_params, lr=1e-2)
        rust_opt = RustAdamW(rust_params, lr=1e-2)
        generator = torch.Generator().manual_seed(11)
        for _ in range(5):
            grads = [torch.randn(p.shape, generator=generator) for p in torch_params]
            for p, grad in zip(torch_params, grads):
                p.grad = grad.clone()
            for p, grad in zip(rust_params, grads):
                p.grad = grad.clone()
            torch_opt.step()
            rust_opt.step()
            torch_opt.zero_grad(set_to_none=True)
            rust_opt.zero_grad(set_to_none=True)
        for torch_p, rust_p in zip(torch_params, rust_params):
            torch.testing.assert_close(rust_p.detach(), torch_p.detach(), atol=1e-5, rtol=1e-5)

    def test_batched_kernel_bit_identical_to_per_tensor(self):
        shapes = [(64, 32), (32,), (48, 16), (16,), (8, 8)]
        weights = [torch.randn(shape) for shape in shapes]
        per_tensor = RustAdamW(
            [w.detach().clone().requires_grad_(True) for w in weights], lr=1e-2
        )
        batched = RustAdamW(
            [w.detach().clone().requires_grad_(True) for w in weights],
            lr=1e-2, batched=True,
        )
        generator = torch.Generator().manual_seed(17)
        for iteration in range(6):
            grads = [torch.randn(shape, generator=generator) for shape in shapes]
            for opt in (per_tensor, batched):
                for offset, (p, grad) in enumerate(zip(opt.params, grads)):
                    if iteration >= 3 and offset >= 3:
                        p.grad = None
                    else:
                        p.grad = grad.clone()
                opt.step()
                opt.zero_grad(set_to_none=True)
        for p_a, p_b in zip(per_tensor.params, batched.params):
            self.assertTrue(torch.equal(p_a.detach(), p_b.detach()))
        for index in per_tensor.state:
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(per_tensor.state[index][key], batched.state[index][key])
                )
            self.assertEqual(
                per_tensor.state[index]["step"], batched.state[index]["step"]
            )

    def test_state_dict_roundtrip_into_torch_adamw(self):
        torch.manual_seed(3)
        base = torch.randn(64, 16)
        rust_param = base.detach().clone().requires_grad_(True)
        rust_opt = RustAdamW([rust_param], lr=1e-2)
        torch_param = base.detach().clone().requires_grad_(True)
        torch_opt = torch.optim.AdamW([torch_param], lr=1e-2)
        generator = torch.Generator().manual_seed(5)
        for _ in range(3):
            grad = torch.randn(base.shape, generator=generator)
            for p, opt in ((rust_param, rust_opt), (torch_param, torch_opt)):
                p.grad = grad.clone()
                opt.step()
                opt.zero_grad(set_to_none=True)
        torch_opt.load_state_dict(rust_opt.state_dict())
        for _ in range(3):
            grad = torch.randn(base.shape, generator=generator)
            for p, opt in ((rust_param, rust_opt), (torch_param, torch_opt)):
                p.grad = grad.clone()
                opt.step()
                opt.zero_grad(set_to_none=True)
        torch.testing.assert_close(
            rust_param.detach(), torch_param.detach(), atol=1e-5, rtol=1e-5
        )

    def test_train_loop_smoke_checkpoint_resume(self):
        from train import make_sequences, smoke_token_stream

        config = ModelConfig(vocab_size=32768, d_model=32, n_layers=1, n_heads=2,
                             ffn_hidden=64, max_seq_len=64)
        stream = smoke_token_stream(4000)
        train_x, train_y, val_x, val_y = make_sequences(stream, 64)
        for optimizer_kind in ("adamw-rust", "adamw-rust-batch"):
            with self.subTest(optimizer_kind=optimizer_kind):
                with tempfile.TemporaryDirectory() as tmp:
                    ckpt = Path(tmp) / "ck.pt"
                    model, state = train(
                        config, train_x, train_y, val_x[:64], val_y[:64],
                        steps=3, batch_size=4, log_every=0, checkpoint_path=ckpt,
                        checkpoint_every=0, generator_seed=1,
                        optimizer_kind=optimizer_kind,
                    )
                    self.assertEqual(state.step, 3)
                    self.assertTrue(
                        all(math.isfinite(t) for t in state.loss_history)
                    )
                    model2, state2 = train(
                        config, train_x, train_y, val_x[:64], val_y[:64],
                        steps=2, batch_size=4, log_every=0, checkpoint_path=ckpt,
                        checkpoint_every=0, generator_seed=1,
                        optimizer_kind=optimizer_kind, resume=True,
                    )
                    self.assertEqual(state2.step, 5)
                    self.assertEqual(len(state2.loss_history), 5)
                    _, _, _, _ = load_checkpoint(
                        ckpt, optimizer_kind=optimizer_kind
                    )


if __name__ == "__main__":
    unittest.main()
