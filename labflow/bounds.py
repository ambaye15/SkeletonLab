"""Finite-sample rank bounds. Conditional on the stated user-supplied error budget."""

import numpy as np


def quantile_range(speeds, p=0.75, fraction=0.10, delta=0.0):
    """At most floor(n*fraction) matched speeds can err arbitrarily. Other speed errors <= delta."""
    x = np.sort(np.asarray(speeds, dtype="float64").ravel())
    if (
        not len(x)
        or not np.isfinite(x).all()
        or x[0] < 0
        or not 0 <= fraction <= 1
        or not 0 <= p <= 1
        or not 0 <= delta < np.inf
    ):
        raise ValueError(
            "Nonnegative finite speeds, tolerance and valid fractions required"
        )
    k = int(np.floor(len(x) * fraction))
    t = (len(x) - 1) * p
    i = int(np.floor(t))
    j = int(np.ceil(t))
    v = t - i

    def bound(r, upper):
        if r < 0:
            return 0.0
        if r >= len(x):
            return np.inf
        return max(0.0, x[r] + (delta if upper else -delta))

    def value(sign):
        a = bound(i + sign * k, sign > 0)
        if i == j:
            return a
        return (1 - v) * a + v * bound(j + sign * k, sign > 0)

    return float(value(-1)), float(value(1))
