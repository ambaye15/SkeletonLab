"""Finite scalar reference recovery. Units and graph edges are chosen by the caller.

Each arc i -> j costs c if h[j]-h[i] <= c. Use np.inf for absent arcs.
For small to medium designs only. Dense closure takes O(n^3) time and O(n^2) space.
This module never reads any reference values from disk.
"""

from dataclasses import dataclass

import numpy as np


class Infeasible(ValueError):
    """A negative cycle precludes any compatible measurement."""


@dataclass
class Fit:
    error: float
    smallest: np.ndarray
    largest: np.ndarray
    distance: np.ndarray
    witness: list[int]

    @property
    def center(self):
        return (self.smallest + self.largest) / 2


def metric_budget(features, group, gain=1.0, drift=np.inf):
    """Complete l-infinity graph plus a within-group oscillation cap."""
    x = np.asarray(features, float)
    g = np.asarray(group)
    if x.ndim == 1:
        x = x[:, None]
    if (
        x.ndim != 2
        or len(x) == 0
        or x.shape[1] == 0
        or not np.isfinite(x).all()
        or g.shape != (len(x),)
    ):
        raise ValueError("Expected finite n x d features and one group label per row")
    if not np.isfinite(gain) or gain < 0 or not drift >= 0:
        raise ValueError("Expected nonnegative gain and drift, gain finite")
    dist = np.max(np.abs(x[:, None, :] - x[None, :, :]), axis=-1)
    return np.minimum(gain * dist, np.where(g[:, None] == g, drift, np.inf))


def _array(cost):
    d = np.array(cost, dtype=float, copy=True)
    if (
        d.ndim != 2
        or d.shape[0] != d.shape[1]
        or not d.size
        or np.isnan(d).any()
        or np.isneginf(d).any()
    ):
        raise ValueError("Expected square matrix with finite costs or +infinity")
    return d


def closure(cost, tol=1e-12):
    """Floyd-Warshall closure preserving zero and negative arcs."""
    d = _array(cost)
    if tol < 0 or not np.isfinite(tol):
        raise ValueError("Expected finite nonnegative tolerance")
    n = len(d)
    hop = np.broadcast_to(np.arange(n), (n, n)).copy()
    np.fill_diagonal(d, np.minimum(d.diagonal(), 0))
    for k in range(n):
        if d.diagonal().min() < -tol:
            raise Infeasible("Negative cycle")
        np.fill_diagonal(d, 0.0)
        candidate = d[:, k, None] + d[k, None, :]
        better = candidate < d - tol
        hop[better] = np.broadcast_to(hop[:, k, None], d.shape)[better]
        np.minimum(d, candidate, out=d, where=better)
    if d.diagonal().min() < -tol:
        raise Infeasible("Negative cycle")
    np.fill_diagonal(d, 0.0)
    return d, hop


def recover(cost, lower, upper=None, scale=1.0, tol=1e-12):
    """Minimize worst absolute error over reference intervals, normalized by scale."""
    d, hop = closure(cost, tol)
    n = len(d)
    a = np.broadcast_to(np.asarray(lower, float), (n,))
    b = np.broadcast_to(np.asarray(upper if upper is not None else lower, float), (n,))
    s = np.broadcast_to(np.asarray(scale, float), (n,))
    if not np.isfinite([a, b, s]).all() or (s <= 0).any() or (b < a).any():
        raise ValueError("Expected finite ordered intervals and positive scales")
    ratio = (b[None, :] - a[:, None] - d) / (s[:, None] + s[None, :])
    i, j = map(int, np.unravel_index(np.argmax(ratio), ratio.shape))
    e = max(0.0, float(ratio[i, j]))
    minimum = (b - e * s - d).max(axis=1)
    maximum = ((a + e * s)[:, None] + d).min(axis=0)
    path = [i]
    while i != j:
        i = int(hop[i, j])
        path.append(i)
        if len(path) > n:
            raise ArithmeticError(
                "Unstable witness path. Check cost scaling and tolerance"
            )
    return Fit(e, minimum, maximum, d, path)


def contrast_limit(cost, contrasts, upper_cap=1.0, iterations=38, tol=1e-12):
    """Approximate jointly feasible kappa in [0,upper_cap], by cycle tests.

    Each tuple (low_node, high_node, gap) imposes h[high]-h[low] >= kappa*gap.
    For a fixed reference-error cap add an anchor node with the two reference
    arcs per observation first. Raises if no kappa in the interval works.
    """
    c = _array(cost)
    triples = list(contrasts)
    if not np.isfinite(upper_cap) or upper_cap < 0 or iterations < 1:
        raise ValueError("Invalid search range")
    for i, j, g in triples:
        if not (
            isinstance(i, (int, np.integer))
            and isinstance(j, (int, np.integer))
            and 0 <= i < len(c)
            and 0 <= j < len(c)
            and np.isfinite(g)
            and g > 0
        ):
            raise ValueError("Expected valid node indices and positive finite gaps")

    def trial(k):
        u = c.copy()
        for i, j, g in triples:
            u[j, i] = min(u[j, i], -k * g)
        closure(u, tol)

    trial(0.0)
    left, right = 0.0, float(upper_cap)
    try:
        trial(right)
    except Infeasible:
        pass
    else:
        return right
    for _ in range(iterations):
        mid = (left + right) / 2
        try:
            trial(mid)
        except Infeasible:
            right = mid
        else:
            left = mid
    return left


def extend(features, values, new_features, gain=1.0, tol=1e-10):
    """Midpoint of two Lipschitz extensions. Supply one row per observation."""
    x = np.asarray(features, float)
    h = np.asarray(values, float)
    z = np.asarray(new_features, float)
    if (
        x.ndim != 2
        or z.ndim != 2
        or x.shape[1] != z.shape[1]
        or h.shape != (len(x),)
        or not np.isfinite(z).all()
        or not np.isfinite(h).all()
    ):
        raise ValueError("Expected n x d and m x d finite features and n scalar values")
    d = metric_budget(x, np.arange(len(x)), gain)
    if (np.abs(h[:, None] - h) > d + tol).any():
        raise ValueError("Training predictions violate supplied gain")
    dist = gain * np.max(np.abs(z[:, None, :] - x[None, :, :]), axis=2)
    return ((h - dist).max(axis=1) + (h + dist).min(axis=1)) / 2


def with_radius(cost, lower, error, upper=None, scale=1.0):
    """Add a final anchor node implementing a fixed worst-error requirement."""
    c = _array(cost)
    n = len(c)
    a = np.broadcast_to(np.asarray(lower, float), (n,))
    b = np.broadcast_to(np.asarray(upper if upper is not None else lower, float), (n,))
    s = np.broadcast_to(np.asarray(scale, float), (n,))
    if (
        not np.isfinite(error)
        or error < 0
        or not np.isfinite([a, b, s]).all()
        or (s <= 0).any()
        or (b < a).any()
    ):
        raise ValueError(
            "Expected finite nonnegative radius, ordered intervals and positive scales"
        )
    out = np.zeros((n + 1, n + 1))
    out[:n, :n] = c
    out[n, :n] = a + error * s
    out[:n, n] = -b + error * s
    return out


def conflicting_cycle(cost, tol=1e-12):
    """Retrieve one negative cycle using Bellman-Ford, or [].

    The first and final listed indices coincide. Verify its sum in the supplied
    cost matrix. Floating-point ties below tol are treated as zero.
    """
    c = _array(cost)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Invalid tolerance")
    n = len(c)
    z = np.zeros(n)
    prev = np.full(n, -1, dtype=int)
    for _ in range(n):
        updated = -1
        for i in range(n):
            candidate = z[i] + c[i]
            improved = np.flatnonzero(candidate < z - tol)
            if len(improved):
                z[improved] = candidate[improved]
                prev[improved] = i
                updated = int(improved[0])
        if updated < 0:
            return []
    for _ in range(n):
        updated = int(prev[updated])
    cycle = [updated]
    for _ in range(n):
        cycle.append(int(prev[cycle[-1]]))
        if cycle[-1] == cycle[0]:
            cycle.reverse()
            if c[cycle[:-1], cycle[1:]].sum() >= -tol:
                raise ArithmeticError("Numerical ambiguity. Review units or tolerance")
            return cycle
    raise ArithmeticError("Cycle reconstruction failed")
