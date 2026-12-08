"""Unit tests for paired WorldModel ablations (FULL vs NO_OBJ_GRAD vs NO_OBJ_WM)."""

from __future__ import annotations

import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch required for world-model ablation tests")
class TestWorldModelAblation(unittest.TestCase):
    def test_forward_equivalence_and_gradient_isolation(self):
        from dexic.world_model.ablations.verify_grad import verify_world_model_ablations

        verify_world_model_ablations(seed=410, batch=4, steps=4)


if __name__ == "__main__":
    unittest.main()
