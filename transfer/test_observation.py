import unittest

import numpy as np

from .run import compare, letterbox, perturb, plain, resize


class ObservationTests(unittest.TestCase):
    def test_letterbox(self):
        frames = np.full((2, 240, 320, 3), 64, dtype=np.uint8)
        masks = np.ones(frames.shape[:3], dtype=np.uint8)
        a, m = letterbox(*resize(frames, masks))
        self.assertEqual(a.shape, (2, 160, 160, 3))
        self.assertTrue(np.all(m[:, 20:140] == 1))
        self.assertEqual(m.sum(), 2 * 120 * 160)
        self.assertTrue((a[:, :20] == 127).all())

    def test_frozen_control(self):
        rng = np.random.default_rng(0)
        still = rng.integers(256, size=(1, 160, 160, 3), dtype=np.uint8)
        images = np.repeat(still, 4, axis=0)
        masks = np.ones(images.shape[:3], dtype=np.uint8)
        y = plain(images, masks)
        self.assertLess(y.max(), 1e-4)
        stats = compare(y, np.zeros_like(y))
        self.assertTrue(np.isnan(stats["correlation"]) and np.isnan(stats["sd_ratio"]))
        noise = perturb(images, "sensor", 702)
        np.testing.assert_array_equal(noise, perturb(images, "sensor", 702))
        self.assertFalse(np.array_equal(noise[0], noise[1]))
        self.assertFalse(np.array_equal(noise, perturb(images, "sensor", 1856)))

    def test_empty_mask(self):
        with self.assertRaises(ValueError):
            resize(
                np.zeros((2, 160, 160, 3), dtype=np.uint8),
                np.zeros((2, 160, 160), dtype=bool),
            )
