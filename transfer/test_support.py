import unittest

import numpy as np

from .support import BASE, Support, feature_names, flag


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Support()

    def test_validated_bound(self):
        with np.load(BASE / "measurements.npz") as d:
            x = d["x"][132:168, :3].reshape(-1, 59, 54)
        rows = [self.s.check(v) for v in x]
        self.assertFalse(any(row["warn"] for row in rows))
        self.assertAlmostEqual(
            max(row["clipped_share"] for row in rows), self.s.threshold
        )
        self.assertEqual(len(feature_names()), x.shape[-1])

    def test_no_test_target_required(self):
        mean = self.s.mean
        self.assertFalse(flag(mean[None, :])["warn"])
        self.assertTrue(flag((mean + 10 * self.s.sd)[None, :])["warn"])
        with self.assertRaises(ValueError):
            flag(mean[None, :] * np.nan)
        with self.assertRaises(ValueError):
            flag(mean)

    def test_single_threshold(self):
        data = self.s.audit()
        self.assertEqual(data["threshold"].nunique(), 1)
        self.assertEqual(data.loc[data.split == "test", "clips"].sum(), 72 * 4)
