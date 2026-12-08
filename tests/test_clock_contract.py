"""Unit tests for continuous training-clock continuation contract."""

from __future__ import annotations

import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch required for clock_contract tests")
class TestClockContract(unittest.TestCase):
    def test_training_clock_monotonic_and_saturated(self):
        from dexic.cyclic.clock_contract import training_clock

        carry_end = 1000
        frames = torch.tensor([0, 300, 655, 800, 1000, 1050, 1200], dtype=torch.long)
        clk = training_clock(frames, carry_end=carry_end)

        self.assertAlmostEqual(float(clk[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(clk[2].item()), 655.0 / 795.0, places=5)
        # Held constant during extended carry before placement tail
        self.assertAlmostEqual(float(clk[3].item()), 655.0 / 795.0, places=5)
        self.assertAlmostEqual(float(clk[4].item()), 655.0 / 795.0, places=5)
        # Advances cleanly through placement tail and saturates at 1.0
        self.assertGreater(float(clk[5].item()), float(clk[4].item()))
        self.assertAlmostEqual(float(clk[-1].item()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
