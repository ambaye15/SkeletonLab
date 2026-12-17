"""Compose visible surface displacements at 24 Hz for the decimated 12 Hz films."""

import numpy as np


def compose(src, mid, end, u, v, visible_u, visible_v):
    """Return source locations and two-step displacements for bilinear and nearest sampling.

    All interframe vectors are in native (x, y) pixels, indexed on the source grid.
    The nearest mid-frame pixel must have the same identity and be visible in the
    next frame. Bilinear interpolation uses only valid same-identity neighbors.
    The rounded final location must have the correct identity under both rules.
    """
    h, w = src.shape
    if not (
        src.shape == mid.shape == end.shape == visible_u.shape == visible_v.shape
        and u.shape == v.shape == (h, w, 2)
    ):
        raise ValueError("Mismatched flow or visibility arrays")

    y, x = np.nonzero((src != 0) & visible_u)
    start = np.stack((x, y), 1)
    b = src[y, x]
    a = u[y, x]
    p = start + a

    def located(q, ids):
        i, j = np.rint(q).astype(int).T
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        i, j = i.clip(0, w - 1), j.clip(0, h - 1)
        return ok & (ids[j, i] == b), i, j

    keep, i, j = located(p, mid)
    keep &= visible_v[j, i]
    nearest = a + v[j, i]
    total = np.zeros_like(a, dtype=np.float64)
    weights = np.zeros(len(a))
    for dx in (0, 1):
        for dy in (0, 1):
            corner = np.floor(p) + [dx, dy]
            good, i, j = located(corner, mid)
            good &= visible_v[j, i]
            k = np.prod(1 - np.abs(p - corner), axis=1) * good
            total += np.where(good[:, None], v[j, i], 0.0) * k[:, None]
            weights += k
    linear = a + total / np.maximum(1e-12, weights[:, None])
    keep &= (
        (weights > 0)
        & located(start + linear, end)[0]
        & located(start + nearest, end)[0]
    )
    return start[keep], linear[keep], nearest[keep]


def load_pair(data, t):
    """Unpack the archive's row-major foreground vectors."""
    ids = data["bone"][t]
    block = slice(*data["offsets"][t : t + 2])
    flow = np.zeros(ids.shape + (2,), dtype=np.float32)
    visible = np.zeros_like(ids, dtype=bool)
    flow[ids > 0] = data["flow"][block]
    visible[ids > 0] = data["visible"][block]
    return flow, visible


def reference(data):
    """Normalized two-step projected speed in source silhouette heights/second."""
    ids = data["bone"]
    rows = []
    for t in range(0, len(ids) - 2, 2):
        u, vu = load_pair(data, t)
        v, vv = load_pair(data, t + 1)
        start, linear, nearest = compose(*ids[t : t + 3], u, v, vu, vv)
        h = int(np.ptp(np.where(ids[t])[0])) + 1

        def measure(w, height=h):
            return np.quantile(np.linalg.norm(w, axis=1), 0.75) * (12.0 / height)

        rows.append(
            {
                "frame_24hz": t,
                "pixels": len(start),
                "source_count": np.count_nonzero(ids[t]),
                "truth": measure(linear),
                "nearest": measure(nearest),
            }
        )
    return rows
