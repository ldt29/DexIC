"""Unit tests for vectorized 200 Hz physical grasp audit (Grade A / B / C)."""

from __future__ import annotations

import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch required for grasp_metrics tests")
class TestGraspMetrics(unittest.TestCase):
    def test_classify_h2_and_g1_links(self):
        from dexic.evaluation.grasp_metrics import classify

        self.assertEqual(classify("/World/envs/env_0/Robot/dex5_left_Link_14L/col"), (0, 0, 0))
        self.assertEqual(classify("/World/envs/env_0/Robot/dex5_right_Link_24R/col"), (0, 1, 1))
        self.assertEqual(classify("/World/envs/env_0/Robot/L_thumb_tip/col"), (0, 0, 0))
        self.assertEqual(classify("/World/envs/env_0/Robot/R_hand_base_link/col"), (1, 1, -1))
        self.assertEqual(classify("/World/ground/plane"), (7, -1, -1))

    def test_grade_a_and_penetration_downgrade(self):
        from dexic.evaluation.grasp_metrics import compute, grade_a

        n = 12
        # Two opposing contacts per step (left thumb vs right index), >1N, upward support, 2mm penetration
        world = torch.arange(n).repeat_interleave(2)
        source = torch.zeros(2 * n, dtype=torch.long)  # fingers
        side = torch.tensor([0, 1]).repeat(n)
        finger = torch.tensor([0, 1]).repeat(n)
        normal = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]).repeat(n, 1)
        force_world = torch.tensor([[5.0, 0.0, 8.0], [-5.0, 0.0, 8.0]]).repeat(n, 1)
        force_normal = torch.full((2 * n,), 5.0)
        depth_ok = torch.full((2 * n,), 0.002)
        valid = torch.ones(2 * n, dtype=torch.bool)

        m_ok = compute(world, source, side, finger, normal, force_world, force_normal, depth_ok, valid, n)
        res_a = grade_a(m_ok, eligible=torch.ones(n, dtype=torch.bool), strict_success=True)
        self.assertEqual(res_a["grade"], "A")
        self.assertTrue(res_a["grade_a_success"])

        # Peak penetration >= 5mm must downgrade Grade A -> Grade B
        depth_deep = torch.full((2 * n,), 0.008)
        m_deep = compute(world, source, side, finger, normal, force_world, force_normal, depth_deep, valid, n)
        res_b = grade_a(m_deep, eligible=torch.ones(n, dtype=torch.bool), strict_success=True)
        self.assertEqual(res_b["grade"], "B")
        self.assertFalse(res_b["grade_a_success"])


if __name__ == "__main__":
    unittest.main()
