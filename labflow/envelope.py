"""Sharp identification geometry in a Hilbert space of dimension at least two."""

import math
import numpy as np


def summary(y, z):
    y, z = [np.asarray(x, float).ravel() for x in (y, z)]
    if y.shape != z.shape or y.size < 2:
        raise ValueError("Use matched vectors in dimension >= 2")
    m = (y + z) / 2
    d = (y - z) / 2
    D = np.linalg.norm(d)
    if D > 0:
        axis = d / D
        a = m @ axis
        b = np.linalg.norm(m - a * axis)
    else:
        a = 0.0
        b = np.linalg.norm(m)
    return dict(a=float(a), b=float(b), D=float(D))


def sharp(a, b, D, rho):
    """Sharp min and max signal norm subject to a one-sided error cosine cap. At rho=1 there is no restriction."""
    if not (0 <= rho <= 1 and b >= 0 and D >= 0):
        raise ValueError("Invalid cap or length")
    if rho == 1:
        return 0.0, np.inf
    if D == 0:
        z = np.hypot(a, b)
        return z, z
    B = D / np.sqrt((1 - rho) * (1 + rho))
    A = rho * B
    # Rationalize the lower difference near the high-correlation limit.
    gap = a * a + b * b - D * D - 2 * A * b
    return max(0.0, gap / (np.hypot(a, b - A) + B)), float(np.hypot(a, b + A) + B)


def angle(v, w):
    den = np.linalg.norm(v) * np.linalg.norm(w)
    return float(np.clip((v @ w) / den, -1, 1)) if den > 0 else 0.0


def ratio(a, b):
    return a / b if b else (np.inf if a else 0.0)


def metrics(x, y, z):
    x, y, z = [v.reshape(-1).astype(float) for v in (x, y, z)]
    u = y - x
    v = z - x
    r = summary(y, z)
    mid = (y + z) / 2
    r.update(
        truth=np.linalg.norm(x),
        mp=np.linalg.norm(y),
        yolo=np.linalg.norm(z),
        mid=np.linalg.norm(mid),
        cos=angle(u, v),
        aligned_mp=angle(u, x),
        aligned_yolo=angle(v, x),
        shared=u @ v,
        interaction=(u + v) @ x,
        cross=y @ z,
        radial=ratio(np.linalg.norm(mid - x), r["D"]),
        scalar=ratio(abs(np.linalg.norm(mid) - np.linalg.norm(x)), r["D"]),
    )
    assert np.isclose(r["truth"] ** 2 + r["shared"] + r["interaction"], r["cross"])
    return r


def quantile(values, coverage=0.90, limit=1.0):
    s = sorted(values)
    if not s or not 0 < coverage < 1:
        raise ValueError("Check calibration sample")
    k = math.ceil((len(s) + 1) * coverage)
    return max(0.0, s[k - 1]) if k <= len(s) else limit


def interval(r, kind, t):
    if kind == "angle":
        return sharp(r["a"], r["b"], r["D"], t)
    if np.isinf(t):
        return 0.0, np.inf
    if kind in ["scalar", "radial"]:
        return max(0.0, r["mid"] - t * r["D"]), r["mid"] + t * r["D"]
    raise ValueError(kind)


def required_cap(a, b, D, norm):
    """Lowest nonnegative angle cap whose identified norm interval covers the supplied reference norm."""
    if norm < 0:
        raise ValueError("Nonnegative norm required")

    def contains(k):
        lo, hi = sharp(a, b, D, k)
        return lo <= norm <= hi

    if contains(0.0):
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(56):
        m = (lo + hi) / 2
        if contains(m):
            hi = m
        else:
            lo = m
    return hi


def reference_bounds(R2, Y2, cross, eps):
    """Bound the signed variance interaction and movement energy within radius eps of a reference. cross is TWICE the measured inner product."""
    if min(R2, Y2, eps) < 0:
        raise ValueError("Invalid squared norm or radius")
    g = np.sqrt(max(0, Y2 / 4 - cross / 2))
    return (Y2 / 2 - 2 * (g + eps) ** 2, Y2 / 2 - 2 * max(0.0, g - eps) ** 2), (
        max(0.0, np.sqrt(R2) - eps) ** 2,
        (np.sqrt(R2) + eps) ** 2,
    )
