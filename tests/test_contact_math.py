"""Unit tests for differentiable contact proximity and thumb-finger opposition math."""

from __future__ import annotations

import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch required for contact_math tests")
class TestContactMath(unittest.TestCase):
    def test_antipodal_opposition_beats_same_side_contact(self):
        from dexic.world_model.h2.contact_math import box_surface_query, contact_scores

        surface = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        labels = torch.ones((1, 2, 5), dtype=torch.float32)

        # Antipodal: thumb at +x, four fingers at -x
        pts_opposed = torch.zeros((1, 2, 5, 3), dtype=torch.float32)
        pts_opposed[:, :, 0, 0] = 0.01
        pts_opposed[:, :, 1:, 0] = -0.01

        # Same side: thumb and fingers all at +x
        pts_same = torch.zeros((1, 2, 5, 3), dtype=torch.float32)
        pts_same[:, :, :, 0] = 0.01

        d_opp, r_opp = contact_scores(pts_opposed, labels, tip_indices=(0, 1, 2, 3, 4), surface=surface)
        d_same, r_same = contact_scores(pts_same, labels, tip_indices=(0, 1, 2, 3, 4), surface=surface)

        self.assertAlmostEqual(float(r_opp.item()), 1.0, places=4)
        self.assertAlmostEqual(float(r_same.item()), 0.0, places=4)
        self.assertAlmostEqual(float(d_opp.item()), float(d_same.item()), places=5)

        # Box surface projection works for both interior and exterior points
        lo = torch.tensor([-0.5, -0.5, -0.5])
        hi = torch.tensor([0.5, 0.5, 0.5])
        pts = torch.tensor([[0.4, 0.0, 0.0], [1.0, 0.0, 0.0]], requires_grad=True)
        nearest, dist = box_surface_query(pts, lo, hi)
        self.assertAlmostEqual(float(dist[0].item()), 0.1, places=5)
        self.assertAlmostEqual(float(dist[1].item()), 0.5, places=5)
        dist.sum().backward()
        self.assertTrue(torch.isfinite(pts.grad).all())


if __name__ == "__main__":
    unittest.main()
