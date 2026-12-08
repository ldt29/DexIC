"""Unit tests for automatic SE(2) cycle retrieval, accumulation, and seam blending."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import scipy  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@unittest.skipUnless(HAS_SCIPY, "scipy required for SE(2)/SO(3) cyclic_ref tests")
class TestCyclicRef(unittest.TestCase):
    def test_se2_cycle_extraction_and_accumulation(self):
        from dexic.cyclic.cyclic_ref import CyclicReference, Reference, find_cycles

        dt = 0.02
        period = 40
        T = 140
        t = np.arange(T) * dt
        omega = 2.0 * np.pi / (period * dt)
        vx = 0.8
        qpos = np.zeros((T, 7 + 4), dtype=float)
        qpos[:, 0] = vx * t
        qpos[:, 2] = 0.95 + 0.02 * np.sin(omega * t)
        qpos[:, 3] = 1.0  # identity quaternion (WXYZ)
        qpos[:, 7] = 0.3 * np.sin(omega * t)
        qpos[:, 8] = -0.3 * np.sin(omega * t)
        qpos[:, 9] = 0.2 * np.cos(omega * t)
        qpos[:, 10] = -0.2 * np.cos(omega * t)

        foot_contact = np.zeros((T, 2), dtype=float)
        foot_contact[:, 0] = (np.sin(omega * t) >= 0).astype(float)
        foot_contact[:, 1] = (np.sin(omega * t) < 0).astype(float)

        ref = Reference(qpos=qpos, dt=dt, foot_contact=foot_contact)
        cands = find_cycles(ref, min_frames=30, max_frames=60, margin=10)
        self.assertGreater(len(cands), 0)
        best = cands[0]
        cyc = CyclicReference(ref, best["start"], best["end"], blend_frames=8)
        mat = cyc.materialize(cycles=5)

        disp_x = float(mat.qpos[-1, 0] - mat.qpos[0, 0])
        self.assertGreater(disp_x, 2.5)
        self.assertTrue(np.isfinite(mat.qpos).all())
        self.assertTrue(np.isfinite(mat.qvel).all())
        report = cyc.seam_report(cycles=5)
        self.assertEqual(len(report["seams"]), 4)
        self.assertLess(report["finite_difference_error_max"], 1e-6)


if __name__ == "__main__":
    unittest.main()
