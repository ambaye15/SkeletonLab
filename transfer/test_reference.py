import unittest

import numpy as np

from .reference import compose, reference


class SurfaceTests(unittest.TestCase):
    def test_native_units(self):
        ids = np.ones((3, 12, 12), np.uint8)
        data = {
            "bone": ids,
            "flow": np.tile([1.0, 0.0], (288, 1)),
            "offsets": np.arange(3) * 144,
            "visible": np.ones(288, bool),
        }
        (r,) = reference(data)
        self.assertEqual(r["pixels"], 120)
        self.assertEqual(r["truth"], 2.0)
        self.assertEqual(r["nearest"], 2.0)

    def test_subpixel_and_identity(self):
        m = np.ones((5, 6), np.uint8)
        start = np.zeros(m.shape, bool)
        start[2, 2] = True
        mid = m.copy()
        end = m.copy()
        u = np.zeros(m.shape + (2,))
        u[2, 2] = [0.25, 0.0]
        v = np.zeros_like(u)
        v[2, 3] = [2.0, 0.0]
        valid = m > 0

        def get():
            return compose(m, mid, end, u, v, start, valid)

        a, b, c = get()
        np.testing.assert_allclose(a, [[2, 2]])
        np.testing.assert_allclose(b, [[0.75, 0.0]])
        np.testing.assert_allclose(c, [[0.25, 0.0]])
        mid[2, 3] = 2
        np.testing.assert_allclose(get()[1], [[0.25, 0.0]])
        end[2, 2] = 2
        self.assertEqual(len(get()[0]), 0)
        end[2, 2] = 1
        valid[2, 2] = False
        self.assertEqual(len(get()[0]), 0)


if __name__ == "__main__":
    unittest.main()
