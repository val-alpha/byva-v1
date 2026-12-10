"""Tests for the D-0034 CLI flag unification (training/train.py).

Covers the `--method` / `--optimizer` resolution. Skipped when PyTorch is
not installed (train.py imports torch at module level; data-pipeline CI
job convention).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from train import METHOD_OPTIMIZERS, resolve_optimizer_kind

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
class TestResolveOptimizerKind(unittest.TestCase):
    def test_method_maps_to_track_optimizer(self):
        # D-0033 mapping: pytorch is the default torch AdamW; the hybrid
        # track maps to the P5 per-tensor kernel (the measured reference).
        self.assertEqual(resolve_optimizer_kind("pytorch", None), "adamw")
        self.assertEqual(
            resolve_optimizer_kind("ne2410-hybrid-pytorch", None), "adamw-rust"
        )

    def test_no_selector_defaults_to_adamw(self):
        self.assertEqual(resolve_optimizer_kind(None, None), "adamw")

    def test_optimizer_passthrough_includes_batched(self):
        # The batched P6 variant stays reachable through the fine-grained
        # --optimizer flag only.
        self.assertEqual(
            resolve_optimizer_kind(None, "adamw-rust-batch"), "adamw-rust-batch"
        )
        self.assertEqual(resolve_optimizer_kind(None, "adamw"), "adamw")

    def test_method_and_optimizer_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            resolve_optimizer_kind("pytorch", "adamw")

    def test_mapping_covers_all_method_choices(self):
        self.assertEqual(
            set(METHOD_OPTIMIZERS), {"pytorch", "ne2410-hybrid-pytorch"}
        )


if __name__ == "__main__":
    unittest.main()
