"""Deterministic summaries and certificates for synchronized time series."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import pdist


def trace(x):
    x = np.asarray(x, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite 1D series")
    return x


def rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, float)))))


def variance_interval(lo, hi):
    """Sharp population variance bounds for <=20 independent interval choices.

    Here 'independent' means the feasible set is a Cartesian product, not a
    probabilistic independence assumption. The maximum enumerates vertices.
    """
    a, b = trace(lo), trace(hi)
    if a.shape != b.shape or (b < a).any() or len(a) > 20:
        raise ValueError("Expected 2-20 ordered intervals")
    c = (
        brentq(lambda t: t - np.clip(t, a, b).mean(), a.min(), b.max())
        if a.min() < b.max()
        else a.min()
    )
    vmin = float(np.var(np.clip(c, a, b)))
    vmax = 0.0
    for batch in range(0, 1 << len(a), 8192):
        flags = (
            np.arange(batch, min(1 << len(a), batch + 8192))[:, None]
            >> np.arange(len(a))
            & 1
        )
        vmax = max(vmax, float(np.var(np.where(flags, b, a), axis=1).max()))
    return vmin, vmax


def coord_bounds(x, y, ex, ey):
    """Bound signed Pearson correlation given RMS radii ex and ey."""
    x, y = trace(x), trace(y)
    if x.shape != y.shape or not np.isfinite([ex, ey]).all() or min(ex, ey) < 0:
        raise ValueError("Invalid pair or radii")
    x = x - x.mean()
    y = y - y.mean()
    sx, sy = rms(x), rms(y)
    if sx <= ex or sy <= ey:
        raise ValueError("A constant trace remains possible")
    t = np.arccos(np.clip(np.mean(x * y) / (sx * sy), -1, 1))
    p = np.arcsin(ex / sx) + np.arcsin(ey / sy)
    return float(np.cos(min(np.pi, t + p))), float(np.cos(max(0, t - p)))


def grid_peak(x):
    """Winner and exact RMS distance to a tie for positive DFT bins, ignoring DC."""
    x = trace(x)
    n = len(x)
    if n < 4:
        raise ValueError("At least two positive bins are required")
    a = np.abs(np.fft.rfft(x, norm="forward"))[1:] * np.sqrt(2)
    if n % 2 == 0:
        a[-1] /= np.sqrt(2)
    first, second = np.argsort(a)[-2:][::-1]
    return int(first + 1), float((a[first] - a[second]) / np.sqrt(2))


def windows(x, m, lag=1, normalize=False):
    """Consecutive starts, no wrap. Each delay vector is centered and scaled by sqrt(m)."""
    x = trace(x)
    if m < 2 or lag < 1 or (m - 1) * lag >= len(x):
        raise ValueError("Invalid delay embedding")
    w = np.lib.stride_tricks.sliding_window_view(x, 1 + (m - 1) * lag)[:, ::lag]
    w = (w - w.mean(axis=1, keepdims=True)) / np.sqrt(m)
    if normalize:
        r = np.linalg.norm(w, axis=1, keepdims=True)
        if r.min() == 0:
            raise ValueError("Constant window cannot be normalized")
        w = w / r
    return w


def lifetime(x, m, lag=1, normalize=False):
    """Maximum finite H1 lifetime over F2, using Rips diameter as parameter."""
    from ripser import ripser

    w = windows(x, m, lag, normalize)
    if len(w) < 4:
        return 0.0
    d = ripser(w, maxdim=1, coeff=2)["dgms"][1]
    return float((d[:, 1] - d[:, 0]).max(initial=0.0))


def lifetime_radius(x, y, m, lag=1, normalize=False):
    """Bound absolute change in maximum H1 lifetime via actual pairwise distortion."""
    a, b = windows(x, m, lag, normalize), windows(y, m, lag, normalize)
    if a.shape != b.shape:
        raise ValueError("Series lengths must coincide")
    return float(2 * np.max(abs(pdist(a) - pdist(b)), initial=0.0))


def support_bounds(lo, hi, spurious=0, hidden=0, corrupt=0, q=0.75):
    """Sharp range of linearly interpolated q for nonnegative speed intervals.

    Remove exactly 'spurious' observations. Up to 'corrupt' surviving intervals
    can instead take any nonnegative value. Add exactly 'hidden' unobserved
    target pixels. All indices of the exceptions are unknown. Use +infinity
    at the upper bound when the target is unbounded under these assumptions.
    """
    a, b = np.asarray(lo, float), np.asarray(hi, float)
    d, r, k = spurious, hidden, corrupt
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
        or (a < 0).any()
        or (a > b).any()
        or not 0 <= q <= 1
    ):
        raise ValueError("Invalid intervals or quantile")
    if (
        not all(isinstance(t, (int, np.integer)) and t >= 0 for t in [d, r, k])
        or d + k > len(a)
        or len(a) - d + r < 1
    ):
        raise ValueError("Invalid support counts")
    n = len(a) - d + r
    t = (n - 1) * q
    i, j = int(np.floor(t)), int(np.ceil(t))

    def interpolate(values):
        if i == j or np.isinf(values[j]):
            return float(values[j])
        return float((j - t) * values[i] + (t - i) * values[j])

    low = np.r_[np.zeros(k + r), np.sort(a)[: len(a) - d - k]]
    high = np.r_[np.sort(b)[d + k :], np.full(k + r, np.inf)]
    return interpolate(low), interpolate(high)
