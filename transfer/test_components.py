import unittest

import numpy as np

from .components import decompose


class DecompositionTests(unittest.TestCase):
    def test_orthogonal_errors(self):
        y = np.array([1.0, 3.0, 1.0, 3.0])
        ripple = np.array([0.25, 0.25, -0.25, -0.25])
        mean = 1.0 + y.mean() + 0.5 * (y - y.mean()) + ripple
        stats = decompose(y, np.stack([mean - 0.3, mean + 0.3]))
        for key, target in [
            ("gain", 0.5),
            ("offset_mse", 1.0),
            ("gain_mse", 0.25),
            ("shape_mse", 0.0625),
            ("repeat_mse", 0.09),
        ]:
            self.assertAlmostEqual(stats[key], target)

    def test_static(self):
        stats = decompose(np.zeros(4), np.array([[1.0, 0.0, 1.0, 0.0]]))
        self.assertTrue(np.isnan(stats["gain"]))
        self.assertAlmostEqual(stats["shape_mse"], 0.25)
        self.assertEqual(stats["repeat_mse"], 0.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            decompose([1.0, 2.0], [[np.nan, 2.0]])
