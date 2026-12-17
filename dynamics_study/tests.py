import unittest
import numpy as np, pandas as pd, torch
from .fit import D, infer
from .scene import binary, ptr
from .physics import plan
from .observe import extract, truth
from .__main__ import measure
from .extension import FOLLOW


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_projection(self):
        w = 15
        s = 3
        W = w * s
        H = np.tile(np.eye(4, dtype="f"), (2, 1, 1))
        H[1, 0, 3] = 6
        H[1, 1, 3] = -12
        dep = np.full((W, W), 2, "f")
        owner = np.ones((W, W), "uint8")
        uv = np.zeros((w, w, 2), "f")
        v = np.zeros((w, w), "uint8")
        d2 = dep.copy()
        d2[10, 19] = 1.8
        m2 = owner.copy()
        m2[10, 22] = 0
        binary().project(w, s, *ptr(H, dep, owner, d2, m2, uv, v))
        np.testing.assert_allclose(uv[..., 0], 1)
        np.testing.assert_allclose(uv[..., 1], -2)
        self.assertFalse(v[:2].any())
        self.assertFalse(v[:, -1].any())
        self.assertEqual(v.sum(), (w - 2) * (w - 1) - 2)
        self.assertFalse(v[5, 5])
        self.assertFalse(v[5, 6])

    def test_plane(self):
        w = 16
        V = np.array(
            [
                [x * 2, y * 2, 2, 0, 0, -1, 1, 0]
                for x, y in [(2, 2), (13, 2), (13, 13), (2, 13)]
            ],
            "f",
        )
        T = np.array([[0, 1, 2], [2, 3, 0]], "i")
        M = np.tile(np.eye(4, dtype="f")[:3], (2, 1, 1))
        colors = np.full((4, 3), 100, "f")
        rgb = np.zeros((w, w, 3), "uint8")
        d = np.full((w, w), 99, "f")
        ids = np.zeros((w, w), "uint8")
        binary().draw(w, 4, 2, *ptr(V, T, M, colors, rgb, d, ids))
        np.testing.assert_allclose(d[2:14, 2:14], 2, atol=1.0e-6)
        self.assertEqual(ids.sum(), 144)

    def test_known_intensity(self):
        m = np.zeros((2, 160, 160), "uint8")
        m[:, 30:130, 50:100] = 1
        uv = np.zeros((1, 160, 160, 2), "f")
        uv[0, :] = (3, 4)
        np.testing.assert_allclose(truth(m, uv, m[:1]), 0.6, atol=1.0e-6)

    def test_missing(self):
        with self.assertRaises(ValueError):
            extract(
                np.zeros((3, 160, 160, 3), "uint8"), np.zeros((3, 160, 160), "uint8")
            )
        with self.assertRaises(ValueError):
            infer(np.full((59, 54), np.nan))

    def test_design(self):
        df = pd.concat([pd.read_csv(D / f) for f in ["physical.csv", "confirm.csv"]])
        self.assertEqual(df.seed.nunique(), 312)
        self.assertTrue(df.passed.all())
        self.assertEqual(
            df.groupby("split").size().to_dict(),
            dict(train=132, validation=36, test=72, confirmation=72),
        )
        for r in df.itertuples():
            self.assertEqual(plan(r.id)[:3], (r.task, r.style, r.seed))

    def test_confirm(self):
        df = pd.read_csv(D / "confirm_scores.csv")
        self.assertEqual(len(df), 72 * 5 * 6)
        a = np.load(D / "confirm.npz")
        b = np.load(D / "confirm_traces.npz")
        self.assertEqual(a["miss"].sum(), 0)
        for i, q in [(0, 0), (2, 2), (3, 3), (47, 4), (71, 1)]:
            m, flag = measure(a["x"][i, q])
            self.assertIn(flag["selection"], ("joint", "broad"))
            for method in m:
                np.testing.assert_allclose(
                    m[method], b[method][i, q], rtol=2.0e-5, atol=2.0e-6
                )
        decomp = pd.read_csv(D / "confirm_separation.csv")
        np.testing.assert_allclose(
            decomp.filter(regex="_mse$").sum(1), decomp.mse, atol=1.0e-12
        )
        for method in ["raw", "joint", "broad", "switch"]:
            a0 = df[df.method == method].mae.mean()
            self.assertAlmostEqual(
                a0,
                np.abs(b[method][:, :, :, 0] - b["truth"][:, None, :, 0]).mean(),
                places=6,
            )
