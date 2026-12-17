"""Public tests with synthetic fixtures and one full dynamic simulation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from .profile import PHASE, draw, load, read
from .robot import PAD, command, simulate


class ShoulderTests(unittest.TestCase):
    def test_chord_extraction(self):
        m = np.array(
            [
                [1, 7, 0, 1, 201, 60, 0],
                [1, 8, 0, 2, 101, 30, 0],
                [1, 7, 1, 3, 101, 30, 0],
                [2, 7, 0, 1, 101, 30, 1],
            ]
        )
        paths = np.zeros((4, 3, 2, 465))
        pos = np.sin(PHASE * np.pi) ** 2
        theta = pos * np.pi * 0.75
        paths[0, 0, 1] = pdist(
            np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mock.npz"
            np.savez(path, meta=m, paths=paths)
            ids, duration, peak, profile = read(path)
        self.assertEqual(len(ids), 1)
        self.assertEqual(duration[0], 2)
        self.assertAlmostEqual(peak[0], 135)
        np.testing.assert_allclose(profile[0], pos, atol=1e-8)

    def test_command(self):
        self.assertEqual(draw(3), draw(3))
        self.assertNotEqual(draw(3), draw(5))
        for seed in range(50):
            m = draw(seed)
            self.assertTrue(1.75 <= m["motion_s"] <= 4)
            q = command(m, np.linspace(0, m["motion_s"] + 2 * PAD, 500))
            self.assertGreaterEqual(q.min(), 14.0)
            self.assertLessEqual(q.max(), 129.0)
            self.assertAlmostEqual(q[0], 14)
            self.assertAlmostEqual(q[-1], 14)

    def test_distribution(self):
        m = load()
        self.assertEqual(len(m["mean"]), 11)
        self.assertGreaterEqual(np.linalg.eigvalsh(m["cov"]).min(), -1e-9)

    def test_dynamics(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial"
            stats = simulate(0, path)
            self.assertTrue(stats["passed"])
            self.assertEqual(stats["primary"], "shoulder_r.abduction")
            self.assertLess(stats["shape_rmse"], 0.02)
            with np.load(path / "rig.npz") as f:
                self.assertEqual(str(f["movement"]), stats["task"])
            with np.load(path / "dynamics.npz") as f:
                self.assertTrue(np.isfinite(f["q"]).all())
                self.assertFalse(f["external"].any())


if __name__ == "__main__":
    unittest.main()
