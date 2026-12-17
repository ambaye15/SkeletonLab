"""Local flow calibration for the fixed-camera benchmark. Input BGR images + binary masks only."""

from pathlib import Path
import numpy as np
import cv2 as cv
from functools import lru_cache
from dynamics_study.observe import GRID

ROOT = Path(__file__).resolve().parent
K = 4


def norm(v):
    return cv.magnitude(v[..., 0], v[..., 1])


def fields(a, b, ma, mb):
    """Unmodified OpenCV DIS and three refinements. No view labels or part identities."""
    if (
        a.shape != (160, 160, 3)
        or b.shape != a.shape
        or ma.shape != a.shape[:2]
        or mb.shape != ma.shape
        or a.dtype != np.uint8
        or b.dtype != np.uint8
    ):
        raise ValueError("Expected two 160x160 BGR uint8 frames and two aligned masks.")
    ma, mb = [(z > 0).astype("uint8") for z in [ma, mb]]
    g, j = [cv.cvtColor(z, cv.COLOR_BGR2GRAY) for z in (a, b)]

    def dis(u, v, fine=False):
        algo = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        if fine:
            algo.setFinestScale(0)
            algo.setPatchStride(2)
        return algo.calc(u, v, None)

    raw = dis(g, j)
    # A robust offset from the static background.
    background = (ma | mb) == 0
    level = (
        float(np.median((j.astype("f") - g)[background])) if background.any() else 0.0
    )
    j = cv.add(j, -level)

    def blur(x, s=0.72):
        return cv.GaussianBlur(x, (5, 5), s)

    fine = dis(blur(g), blur(j), True)

    def silhouette(x, m):
        return blur(np.uint8((x * 0.66 + 79) * m))

    u = silhouette(g, ma)
    v = silhouette(j, mb)
    shape = dis(u, v, True)
    coarse = dis(u, v)
    back = dis(v, u, True)

    def sample(x, flow):
        return cv.remap(x, GRID + flow, None, cv.INTER_LINEAR)

    def mean(x, r=7):
        return cv.blur(x, (r, r))

    def residual(w):
        return cv.absdiff(g, sample(j, w)).astype("f")

    def grad(x):
        return cv.magnitude(cv.Sobel(x, cv.CV_32F, 1, 0), cv.Sobel(x, cv.CV_32F, 0, 1))

    z = [
        cv.distanceTransform(ma, cv.DIST_L2, 3),
        mean(ma.astype("f"), 15),
        g.astype("f"),
        mean(g.astype("f"), 15),
        mean(grad(g)),
        mean(cv.absdiff(g, j).astype("f")),
        np.full_like(g, abs(level), dtype="f"),
        np.full_like(
            g,
            cv.mean(cv.absdiff(g, blur(g, 1.2)), mask=background.astype("uint8"))[0],
            dtype="f",
        ),
    ]
    estimates = [raw, fine, shape, coarse]
    for w in estimates:
        z.extend(
            [
                norm(w),
                mean(norm(w), 13),
                norm(w - mean(w)),
                norm(w + sample(back, w)),
                mean(residual(w)),
                mean(1 - sample(mb.astype("f"), w)),
            ]
        )
    for k, x in enumerate(estimates):
        for y in estimates[:k]:
            z.append(norm(x - y))
    x = np.log1p(np.stack(z, axis=-1).clip(min=0))
    return x, np.stack(estimates, axis=-2)


@lru_cache(maxsize=1)
def weights():
    return dict(np.load(ROOT / "weights.npz"))


def blend(x, c, w=None):
    if w is None:
        w = weights()
    h = ((x - w["mu"]) / w["sd"]).clip(-5, 5)
    for i in [0, 2, 4]:
        h = h @ w[f"W{i}"] + w[f"b{i}"]
        if i != 4:
            h = h / (1 + np.exp(-h.clip(-40, 40)))
    l = h[..., :K]
    p = np.exp(l - l.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    # A bounded nonnegative rescaling of a convex combination of displacements.
    amp = 2 / (1 + np.exp(-h[..., K : K + 1].clip(-40, 40)))
    return amp * (c * p[..., None]).sum(axis=-2)


def pair(a, b, ma, mb):
    """Return an H x W x 2 field in pixels per pair. Background is outside the domain."""
    x, c = fields(a, b, ma, mb)
    m = ma > 0
    flow = np.full(a.shape[:2] + (2,), np.nan, dtype="f")
    flow[m] = blend(x[m], c[m])
    return flow
