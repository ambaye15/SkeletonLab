"""Run with python -m dynamics_study.test_topo. No generated files required."""

import math
import time
import unittest
import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
import torch
from .topo import persistence, _native, _pairs, _python_pairs


def sample():
    rng = np.random.default_rng(83)
    t = np.arange(59) / 12
    s = np.sin(t[None, :] * 2 * np.pi * np.linspace(0.25, 4, 31)[:, None])
    return np.vstack(
        [
            rng.normal(size=(64, 59)),
            s,
            np.zeros(59),
            t,
            np.ones(59),
            rng.integers(-1, 2, size=(16, 59)),
        ]
    ).astype(np.float64)


def pairwise(x):
    window = np.lib.stride_tricks.sliding_window_view(x - x.mean(), 6)[::2]
    return pdist(window / math.sqrt(6))


def reference(d):
    h = ripser(squareform(d), distance_matrix=True, coeff=2, maxdim=1)["dgms"][1]
    return (h[:, 1] - h[:, 0]).max(initial=0.0)


class TestPersistence(unittest.TestCase):
    def test_agreement(self):
        x = sample()
        d = np.stack([pairwise(row) for row in x])
        expected = np.array([reference(row) for row in d])
        np.testing.assert_array_equal(_pairs(d), _python_pairs(d))
        for dtype in (torch.float64, torch.float32):
            y = persistence(torch.tensor(x, dtype=dtype)).numpy()
            err = np.abs(y - expected).max()
            print(f"{len(y)} traces, {dtype}, max discrepancy vs ripser {err:.3g}")
            self.assertLess(err, 1e-6)

    def test_gradient(self):
        x = torch.tensor(sample()[:8], requires_grad=True)
        y = persistence(x)
        y.sum().backward()
        self.assertTrue((x.grad.abs().sum(1) > 0).all())
        # Perturb every coordinate independently across the eight traces.
        dx = torch.eye(59, dtype=x.dtype)[:, None, :] * 1e-6
        with torch.no_grad():
            yp = persistence((x + dx).reshape(-1, 59)).reshape(59, -1).T
            ym = persistence((x - dx).reshape(-1, 59)).reshape(59, -1).T
        err = torch.max(torch.abs(x.grad - (yp - ym) / 2e-6)).item()
        print(
            f"{x.numel()} partial derivatives, max central difference error {err:.3g}"
        )
        self.assertLess(err, 1e-7)

    def test_invariance_and_flat(self):
        x = torch.tensor(sample()[:16])
        torch.testing.assert_close(persistence(7 - 2 * x), 2 * persistence(x))
        flat = torch.ones((4, 59), requires_grad=True)
        y = persistence(flat)
        self.assertEqual(y.abs().max().item(), 0.0)
        y.sum().backward()
        self.assertEqual(flat.grad.abs().max().item(), 0.0)

    def test_input(self):
        with self.assertRaises(ValueError):
            persistence(torch.randn(2, 60))
        with self.assertRaises(ValueError):
            persistence(torch.full((2, 59), float("nan")))
        with self.assertRaises(TypeError):
            persistence(torch.ones((5, 59), dtype=torch.int64))


if __name__ == "__main__":
    torch.set_num_threads(1)
    x = torch.tensor(sample()[:64], dtype=torch.float32, requires_grad=True)
    persistence(x).sum().backward()
    timings = []
    for _ in range(30 if _native() is not None else 3):
        t0 = time.perf_counter()
        persistence(x).sum().backward()
        timings.append(time.perf_counter() - t0)
    print(
        f"Native reduction {_native() is not None}, median elapsed "
        f"{np.median(timings) * 1e3:.2f} ms forward and backward for 64 traces"
    )
    unittest.main()
