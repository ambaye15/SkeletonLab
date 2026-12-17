"""Recompute examples, compare with independent optimizers and check extreme cases."""

import json
import warnings
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from frontier import (
    Infeasible,
    conflicting_cycle,
    contrast_limit,
    extend,
    metric_budget,
    recover,
    with_radius,
)
from stability import (
    coord_bounds,
    grid_peak,
    lifetime,
    lifetime_radius,
    rms,
    support_bounds,
    variance_interval,
    windows,
)
from study import load_data

BASE = Path(__file__).resolve().parent


def independently_optimize(cost, a, b, s):
    n = len(a)
    ii, jj = np.where(np.isfinite(cost))
    eye = np.eye(n)
    inequalities = np.vstack([eye[jj] - eye[ii], eye, -eye])
    A = np.column_stack((inequalities, np.r_[np.zeros(len(ii)), -s, -s]))
    B = np.r_[cost[ii, jj], a, -b]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Unrecognized options detected", OptimizeWarning
        )
        ans = linprog(
            np.r_[np.zeros(n), 1],
            A_ub=A,
            b_ub=B,
            bounds=[(None, None)] * n + [(0, None)],
            method="highs",
            options={"threads": 1},
        )
    assert ans.success
    return ans.fun


def graph_checks(rng):
    worst = 0.0
    for _ in range(120):
        n = rng.integers(2, 15)
        z = rng.normal(size=n)
        c = z[None, :] - z[:, None] + rng.uniform(0, 2, (n, n))
        c[rng.random((n, n)) < 0.5] = np.inf
        a = rng.normal(size=n)
        b = a + rng.uniform(0, 1, n)
        s = rng.uniform(0.3, 3, n)
        result = recover(c, a, b, s)
        val = independently_optimize(c, a, b, s)
        worst = max(worst, float(abs(result.error - val)))
        for h in [result.smallest, result.largest, result.center]:
            assert np.all(h[None, :] - h[:, None] <= c + 1e-9)
            assert np.all(np.maximum(b - h, h - a) <= result.error * s + 1e-9)
        anchored = with_radius(c, a, val + 1e-6, b, s)
        assert not conflicting_cycle(anchored)
        if val > 1e-6:
            tight = with_radius(c, a, val - 1e-6, b, s)
            cycle = conflicting_cycle(tight)
            assert (
                cycle
                and cycle[0] == cycle[-1]
                and tight[cycle[:-1], cycle[1:]].sum() < 0
            )
        path = result.witness
        i, j = path[0], path[-1]
        assert (
            abs(sum(c[p, q] for p, q in pairwise(path)) - result.distance[i, j]) < 1e-8
        )
    assert worst < 1e-8
    c = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    assert abs(contrast_limit(c, [(0, 1, 1), (1, 2, 1)]) - 0.5) < 1e-9
    assert abs(contrast_limit(c, [(0, 1, 1)]) - 1) < 1e-9
    assert recover(np.zeros((2, 2)), [0, 2]).error == 1
    assert recover(np.array([[0.0, np.inf], [np.inf, 0]]), [0, 2]).error == 0
    try:
        recover([[0, 1], [-2, 0]], [0, 2])
    except Infeasible:
        pass
    else:
        raise AssertionError("Negative cycle accepted")
    x, f, g, labels = load_data()
    fit = recover(metric_budget(x, g, drift=0.02), f)
    assert abs(fit.error - 0.07428537960868473) < 1e-9
    assert np.max(abs(extend(x, fit.center, x) - fit.center)) < 1e-9
    # Integrate the no-drift graph with a global sensitivity test.
    clean = [i for i, v in enumerate(labels) if v[-1] == "clean"]
    cons = [(i, j, f[j] - f[i]) for i in clean for j in clean if f[i] < f[j]]
    bounds = []
    zero = metric_budget(x, g, drift=0.0)
    strict = zero.copy()
    for i, j, gap in cons:
        strict[j, i] = min(strict[j, i], -0.05 * gap)
    path = conflicting_cycle(strict)
    assert path and sum(strict[i, j] for i, j in pairwise(path)) < 0
    certificate = [
        {"source": labels[i], "dest": labels[j], "cost": float(strict[i, j])}
        for i, j in pairwise(path)
    ]
    low, high = int(np.argmin(f)), int(np.argmax(f))
    assert (
        abs(recover(2 * zero, f).distance[low, high] / np.ptp(f) - 0.0737801301622)
        < 1e-8
    )
    for drift in (0.0, 0.02, np.inf):
        c = metric_budget(x, g, drift=drift)
        bounds.append(contrast_limit(c, cons))
    return {
        "LP_cases": 120,
        "max_LP_discrepancy": worst,
        "joint_contrast_caps": bounds,
        "infeasible_5pct_zero_drift": certificate,
    }


def support_checks(rng):
    for n in range(1, 8):
        a = rng.uniform(0, 2, n)
        b = a + rng.random(n)
        for d in range(n):
            for k in range(n - d + 1):
                for r in (0, 2):
                    t = (n - d + r - 1) * 0.75
                    lower, upper = support_bounds(a, b, d, r, k)
                    extrema = []
                    for kept in combinations(range(n), n - d - k):
                        v = list(kept)
                        extrema.append(
                            [
                                np.quantile(np.r_[a[v], np.zeros(k + r)], 0.75),
                                np.quantile(np.r_[b[v], np.full(k + r, 1e6)], 0.75),
                            ]
                        )
                    assert np.isclose(min(z[0] for z in extrema), lower)
                    largest = max(z[1] for z in extrema)
                    assert (np.isinf(upper) and largest > 1e5) or np.isclose(
                        largest, upper
                    )
                    assert np.isinf(upper) == (np.ceil(t) >= n - d - k)
    a = np.arange(1, 11) / 10
    v = support_bounds(a, a, 1, 1, 1)
    assert np.allclose(v, [0.575, 0.975])
    assert np.isinf(support_bounds(a, a, 1, 2, 1)[1])
    return {"observed_10_spurious1_hidden1_corrupt1": v}


def dynamic_checks(rng):
    n = 96
    t = np.arange(n)
    x = np.cos(2 * np.pi * 6 * t / n)
    y = np.sin(2 * np.pi * 8 * t / n)
    winner, rad = grid_peak(x + 0.8 * y)
    tied = 0.9 * (x + y)
    assert (
        winner == 6
        and abs(rad - 0.1) < 1e-12
        and abs(rms(x + 0.8 * y - tied) - rad) < 1e-12
    )
    assert grid_peak(tied)[1] < 1e-12 and grid_peak(0.89 * x + 0.91 * y)[0] == 8
    for _ in range(100):
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        u = rng.normal(size=n) * 0.1
        v = rng.normal(size=n) * 0.1
        l, h = coord_bounds(a, b, rms(u), rms(v))
        assert l <= np.corrcoef(a + u, b + v)[0, 1] <= h
        k, r = grid_peak(a)
        assert k == grid_peak(a + 0.99 * r * u / rms(u))[0]
    lower, upper = variance_interval([-1, 0, 1], [0, 1, 2])
    assert np.allclose([lower, upper], [1 / 6, 14 / 9])
    w = 16
    x = np.sin(2 * np.pi * 6 * t / n)
    x2 = x + 0.03 * np.cos(2 * np.pi * 11 * t / n)
    hx, hy = lifetime(x, w), lifetime(x2, w)
    bound = lifetime_radius(x, x2, w)
    assert abs(hx - hy) <= bound + 2e-6
    e = np.linalg.norm(windows(x, w) - windows(x2, w), axis=1).max()
    assert bound <= 4 * e + 1e-8
    assert (
        lifetime(x, w, normalize=True) > 1
        and abs(
            lifetime(x, w, normalize=True) - lifetime(0.0001 * x, w, normalize=True)
        )
        < 1e-5
    )
    # Aliasing (fps=24). Distinct continuous-time signals give the same samples.
    assert np.allclose(np.cos(2 * np.pi * 6 * t / 24), np.cos(2 * np.pi * 18 * t / 24))
    return {
        "variance_bounds": [lower, upper],
        "tie_radius": rad,
        "H1": [hx, hy],
        "H1_distortion_bound": bound,
        "H1_RMS_bound": 4 * np.sqrt(n / w) * rms(x - x2),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not suppress assertions")
    rng = np.random.default_rng(20261216)
    result = {**graph_checks(rng), **support_checks(rng), **dynamic_checks(rng)}
    payload = json.dumps(result, indent=2, allow_nan=False)
    print(payload)
    (BASE / "verification.json").write_text(payload + "\n")
