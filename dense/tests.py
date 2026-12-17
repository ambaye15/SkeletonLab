"""Run with python -m unittest dense.tests."""

import unittest
import cv2 as cv
import numpy as np
import pandas as pd
from .flow import blend, pair, fields, ROOT
from .cache import PAIRS, hand


class TestLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)
        cls.image = np.random.default_rng(82).integers(
            0, 256, (160, 160, 3), dtype=np.uint8
        )
        cls.mask = np.zeros((160, 160), np.uint8)
        cls.mask[40:120, 35:125] = 1

    def test_domains(self):
        self.assertEqual(len(PAIRS), len(set(PAIRS)))
        self.assertTrue(min(PAIRS) >= 0 and max(PAIRS) < 59)
        self.assertListEqual(
            np.flatnonzero(hand(np.arange(36))).tolist(), [6, 9, *range(16, 32)]
        )
        for name in ["sit", "stand"]:
            extras = np.load(ROOT.parent / "dynamics_study" / "assets" / f"{name}.npz")[
                "extras"
            ]
            np.testing.assert_array_equal(
                hand(16 + np.arange(len(extras))), np.isin(extras[:, 0], [6, 9])
            )

    def test_bounds(self):
        second = np.roll(self.image, 2, axis=1)
        x, c = fields(self.image, second, self.mask, np.roll(self.mask, 2, axis=1))
        p = blend(x, c)
        self.assertEqual(x.shape, (160, 160, 38))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(
            (
                np.linalg.norm(p, axis=-1)
                <= 2 * np.linalg.norm(c, axis=-1).max(axis=-1) + 1e-6
            ).all()
        )
        self.assertGreater(np.median(p[55:105, 55:105, 0]), 1.0)

    def test_static(self):
        v = pair(self.image, self.image, self.mask, self.mask)
        self.assertTrue(np.isnan(v[self.mask == 0]).all())
        self.assertLess(np.median(np.linalg.norm(v[self.mask > 0], axis=-1)), 0.1)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            fields(self.image, self.image, self.mask, self.mask[2:])

    def test_guard(self):
        from .guard import guarded_pair, bounds

        lo, hi = bounds()
        self.assertGreater(hi, lo)
        zero = np.zeros_like(self.image)
        u, used = guarded_pair(zero, zero, self.mask, self.mask)
        self.assertTrue(used)
        self.assertTrue(np.isfinite(u[self.mask > 0]).all())
        d = pd.read_csv(ROOT / "fresh.csv")
        self.assertTrue(set(d.id).isdisjoint(range(240)))
        self.assertTrue(d.fallback_pairs.between(0, len(PAIRS)).all())
        q = d.pivot(index=["id", "view", "region"], columns="method", values="epe")
        flags = (
            d[d.method == "guarded"]
            .set_index(["id", "view", "region"])
            .fallback_pairs.reindex(q.index)
        )
        for n, source in [(0, "blend"), (len(PAIRS), "coarse")]:
            np.testing.assert_allclose(
                q.guarded[flags == n], q[source][flags == n], equal_nan=True
            )

    def test_moving(self):
        d = pd.read_csv(ROOT / "moving.csv")
        self.assertSetEqual(set(d.id), set(range(168, 240)))
        self.assertTrue((d.retained <= d.eligible).all())
        self.assertTrue(
            (d[d.region == "all"].pixels == d[d.region == "all"].retained).all()
        )
        self.assertTrue((d.fitted + d.static <= len(PAIRS)).all())
        self.assertTrue((d.groupby(["id", "region"]).pixels.nunique() == 1).all())

    def test_study(self):
        d = pd.read_csv(ROOT / "motion.csv")
        self.assertSetEqual(set(d.id), set(range(168, 240)))
        g = d.groupby(["id", "region", "view"])
        self.assertTrue((g.pixels.nunique() == 1).all())
        self.assertTrue((g.method.nunique() == 5).all())
        self.assertTrue((d.query("region=='all'").pairs == len(PAIRS)).all())
        self.assertTrue(np.isfinite(d[d.pixels > 0].epe).all())


if __name__ == "__main__":
    unittest.main()
