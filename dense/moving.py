"""Secondary test of fixed weights under camera motion plus independently shifted observation masks."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
import pandas as pd
from dynamics_study.observe import GRID, disturb
from labflow.engine import estimate_camera
from .flow import ROOT, fields, blend
from .cache import hand, PAIRS


def matrix(i, t):
    # Reconstruct the exact simulated camera for evaluation only.
    phase = np.random.default_rng(42000 + i).uniform(0, np.pi * 2)
    p = phase + 2 * np.pi * (t / 12)
    A = cv.getRotationMatrix2D(
        (79.5, 79.5), 1.5 * np.sin(0.83 * p), 1 + 0.018 * np.sin(0.34 * p)
    )
    A[:, 2] += [3 * np.sin(1.12 * p), 2 * np.cos(0.83 * p)]
    return A


def predict(a, b, ma, mb):
    # No exact camera, reference motion, part identities or view ID are passed.
    A, status = estimate_camera(
        cv.cvtColor(a, cv.COLOR_BGR2GRAY), cv.cvtColor(b, cv.COLOR_BGR2GRAY), ma, mb
    )
    if status == "fitted":
        b = cv.warpAffine(
            b,
            A,
            (160, 160),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REFLECT_101,
        )
        mb = cv.warpAffine(
            mb, A, (160, 160), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
        )
    x, c = fields(a, b, ma, mb)
    return np.concatenate([c, blend(x, c)[:, :, None]], axis=2), status


def study(job):
    cv.setNumThreads(1)
    i, root = job
    a = dict(np.load(root / "replay" / f"{i:03d}.npz"))
    frames, m = disturb(a["frames"], (a["ids"] > 0).astype("uint8"), i, "moving")
    coverage = 0
    allrows = []
    status = []
    for t in PAIRS:
        pred, state = predict(*frames[t : t + 2], *m[t : t + 2])
        status.append(state)
        A, B = matrix(i, t), matrix(i, t + 1)
        # Guard against benchmark changes silently invalidating the reference projection.
        for frame, Q in [(t, A), (t + 1, B)]:
            check = cv.warpAffine(
                a["frames"][frame], Q, (160, 160), borderMode=cv.BORDER_REFLECT_101
            )
            np.testing.assert_array_equal(frames[frame], check)
        source = cv.transform(GRID, A)
        target = cv.transform(GRID + a["flow"][t], B)
        valid = a["valid"][t] > 0
        coverage += int(valid.sum())
        visible = valid & (cv.remap(m[t], source, None, cv.INTER_NEAREST) > 0)
        for uv in (source, target):
            visible &= (uv.min(axis=-1) >= 0) & (uv.max(axis=-1) <= 159)
        # Bilinear interpolation of the observed-camera displacement. Convert only the source
        # basis back to original units. Any error in the fitted inter-frame map remains.
        q = source[visible][:, None, :]
        u = np.stack(
            [cv.remap(pred[:, :, k], q, None, cv.INTER_LINEAR)[:, 0] for k in range(5)],
            axis=1,
        )
        u = u @ np.linalg.inv(A[:, :2]).T
        y = a["flow"][t][visible]
        h = hand(a["ids"][t][visible])
        allrows.append((u, y, h))
    u, y, h = [np.concatenate(z) for z in zip(*allrows)]
    speed = np.linalg.norm(y, axis=-1)
    rows = []
    for name, z in [("all", speed >= 0), ("fast_hand", h & (speed > 2))]:
        for k, method in enumerate(["DIS", "fine", "shape", "coarse", "blend"]):
            row = dict(
                id=i,
                region=name,
                method=method,
                pixels=z.sum(),
                eligible=coverage,
                retained=len(y),
                fitted=status.count("fitted"),
                static=status.count("static"),
            )
            if np.any(z):
                row.update(
                    epe=np.linalg.norm(u[z, k] - y[z], axis=-1).mean(),
                    speed_ratio=np.linalg.norm(u[z, k], axis=-1).sum() / speed[z].sum(),
                    signed_gain=(u[z, k] * y[z]).sum() / np.square(y[z]).sum(),
                )
            rows.append(row)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        d = pd.DataFrame(
            [
                r
                for rs in pool.map(study, [(i, a.root) for i in range(168, 240)])
                for r in rs
            ]
        )
    d.to_csv(ROOT / "moving.csv", index=False)
    print(d.groupby(["region", "method"])[["epe", "speed_ratio", "signed_gain"]].mean())
    r = d.query("region=='all' and method=='blend'")
    print(
        "fitted",
        r.fitted.sum(),
        "static",
        r.static.sum(),
        "eligible",
        r.eligible.sum(),
        "retained",
        r.retained.sum(),
    )
