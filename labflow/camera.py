"""Fallback for insufficient sparse background matches. Dense robust similarity fit."""

import cv2 as cv, numpy as np


def dense_register(a, b, ma, mb):
    # Pixels near a moving silhouette and image padding never enter the fit.
    h, w = a.shape
    if min(h, w) < 64:
        return None
    border = max(5, int(min(h, w) * 0.038))

    def bg(mask):
        x = 1 - cv.dilate(
            mask.astype("uint8"), np.ones((2 * border + 1,) * 2, np.uint8)
        )
        x[:border] = 0
        x[-border:] = 0
        x[:, :border] = 0
        x[:, -border:] = 0
        return x

    g = bg(ma)
    f = bg(mb)
    y, x = np.where(g)
    if len(x) < 0.12 * h * w:
        return None
    step = max(1, len(x) // 9500)
    x, y = x[::step].astype("float32"), y[::step].astype("float32")
    u, v = (x - w / 2) / w, (y - h / 2) / w
    r = np.zeros(4, np.float32)
    for sigma in (3.8, 1.9, 1.05):
        da, db = [cv.GaussianBlur(z.astype("float32"), (0, 0), sigma) for z in (a, b)]
        anchor = da[y.astype(int), x.astype(int)]
        gx, gy = [cv.Sobel(db, cv.CV_32F, dx, 1 - dx, scale=1 / 8) for dx in [1, 0]]
        for _ in range(14):
            xx = x + r[0] + u * r[2] - v * r[3]
            yy = y + r[1] + v * r[2] + u * r[3]

            def sample(arr):
                return cv.remap(arr, xx[:, None], yy[:, None], cv.INTER_LINEAR).ravel()

            good = sample(f) > 0
            if good.mean() < 0.34 or good.sum() < 300:
                return None
            ref = anchor[good]
            dest = sample(db)[good]
            sx = sample(gx)[good]
            sy = sample(gy)[good]
            U = u[good]
            V = v[good]
            if np.std(ref) < 4 or np.std(dest) < 4:
                return None
            gain = np.clip(np.std(dest) / np.std(ref), 0.54, 1.85)
            error = dest - gain * ref
            error -= np.median(error)
            J = np.stack([sx, sy, U * sx + V * sy, U * sy - V * sx], 1)
            # Cauchy downweighting suppresses motion on the remaining background.
            wt = 1 / (1 + (error / max(4.0, 2 * np.median(abs(error)))) ** 2)
            G = J.T @ (wt[:, None] * J)
            if np.linalg.eigvalsh(G).min() < 3:
                return None
            change = np.linalg.solve(G, -J.T @ (wt * error))
            r += change
            if np.linalg.norm(change) < 0.025:
                break
    if (
        np.corrcoef(ref, dest)[0, 1] < 0.82
        or np.median(abs(error)) > 10
        or np.linalg.norm(change) > 0.55
    ):
        return None
    a, b = r[2:] / w
    A = np.array(
        [
            [1 + a, -b, r[0] - a * w / 2 + b * h / 2],
            [b, 1 + a, r[1] - b * w / 2 - a * h / 2],
        ],
        np.float32,
    )
    if not 0.85 < np.linalg.det(A[:, :2]) < 1.18 or np.linalg.norm(r[:2]) > 0.1 * w:
        return None
    return A
