"""12 Hz, 160 px square, BGR uint8. Inputs to extract are frames and observed masks only."""

from pathlib import Path
import cv2 as cv, numpy as np
from labflow.engine import estimate_camera, I
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import argparse, json, pandas as pd

VIEWS = ["clean", "sensor", "moving", "unseen"]
W = 160
Y, X = np.indices((W, W), dtype="f")
GRID = np.dstack((X, Y))


def region(mask):
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    if len(rows) < 10 or len(cols) < 10:
        raise ValueError("Insufficient mask support")
    return (int(rows[-1] - rows[0] + 1), (int(cols[0]) + int(cols[-1])) * 0.5)


def truth(ids, flow, valid):
    out = []
    for b, u, v in zip(ids, flow, valid):
        h, x = region(b > 0)
        a = np.linalg.norm(u, axis=-1) * (12 / h)
        out.append([np.percentile(a[(v > 0) & m], 75) for m in (True, X < x, X >= x)])
    return np.array(out, dtype="f")


@lru_cache(1)
def dis():
    return cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)


def one(a, b, ma, mb):
    h, x = region(ma)
    scale = 12.0 / h
    g, j = a, b
    # Restrict camera estimation to background; no knowledge of contamination label.
    A, flag = estimate_camera(g, j, ma, mb)
    if flag == "fitted":
        j = cv.warpAffine(
            j,
            A,
            (W, W),
            flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT_101,
        )
        mb = cv.warpAffine(mb, A, (W, W), flags=cv.WARP_INVERSE_MAP | cv.INTER_NEAREST)
    # Correct global brightness shifts using the observed scene only.
    delta = float(cv.mean(j)[0] - cv.mean(g)[0])
    if abs(delta) > 2:
        j = cv.add(j, -delta)
    g, j = [cv.GaussianBlur(z, (5, 5), 0.9) for z in [g, j]]
    u = dis().calc(g, j, None)
    dest = cv.remap(mb, GRID + u, None, cv.INTER_NEAREST)
    m = (ma > 0) & (dest > 0)
    speed = cv.magnitude(u[:, :, 0], u[:, :, 1]) * scale
    diff = cv.absdiff(g, j)
    resid = cv.absdiff(g, cv.remap(j, GRID + u, None, cv.INTER_LINEAR))
    inside = cv.erode(ma, np.ones((5, 5), np.uint8)) > 0
    raw = []
    stats = []
    for part in [m, m & (X < x), m & (X >= x)]:
        if part.sum() < 20:
            raise ValueError("Insufficient tracked support")
        q = np.percentile(speed[part], [25, 50, 75, 88, 95, 99])
        raw.append(q[2])
        stats.extend(
            [
                *q[:2],
                *q[3:],
                speed[part].std(),
                *u[part].mean(0) * scale,
                *u[part].std(0) * scale,
                diff[part].mean(),
                resid[part].mean(),
            ]
        )
    bg = cv.dilate(ma | mb, np.ones((9, 9), np.uint8)) == 0
    if bg.sum() < 100:
        raise ValueError("Insufficient background")

    def q75(z):
        return np.percentile(z, 75) if len(z) else 0.0

    stats.extend(
        [
            speed[bg].mean(),
            q75(speed[inside]),
            q75(speed[m & ~inside]),
            diff[bg].mean(),
            resid[bg].mean(),
            (ma ^ mb).sum() / ma.sum(),
            (mb.sum() * 1.0 - ma.sum()) / ma.sum(),
            m.sum() / ma.sum(),
            ma.mean(),
            h / W,
            g[m].mean(),
            g[m].std(),
            abs(delta),
            np.linalg.norm(A - I),
            float(flag not in ("static", "fitted")),
        ]
    )
    return raw + stats


def extract(frames, masks):
    if (
        frames.shape != (len(masks), W, W, 3)
        or masks.shape != (len(masks), W, W)
        or len(masks) < 2
        or frames.dtype != np.uint8
    ):
        raise ValueError(
            "Expected two or more 160x160 BGR uint8 images and matching masks"
        )
    ms = (masks > 0).astype(np.uint8)
    gray = [cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in frames]
    return np.array(
        [one(a, b, m, n) for a, b, m, n in zip(gray, gray[1:], ms, ms[1:])], dtype="f"
    )


def disturb(frames, masks, i, name):
    if name == "clean":
        return frames, masks
    rng = np.random.default_rng(40000 + 1000 * VIEWS.index(name) + i)
    seq = []
    mseq = []
    phase = rng.uniform(0, np.pi * 2)
    noise = rng.uniform(5, 16)
    for j, (img, m) in enumerate(zip(frames, masks)):
        t = j / 12.0
        p = phase + 2 * np.pi * t
        if name == "sensor":
            a = (
                img.astype("f") * (1 + 0.16 * np.sin(1.25 * p))
                + rng.standard_normal(img.shape[:2], dtype=np.float32)[:, :, None]
                * noise
            )
            img = cv.imdecode(
                cv.imencode(
                    ".jpg",
                    a.clip(0, 255).astype("uint8"),
                    [cv.IMWRITE_JPEG_QUALITY, 48],
                )[1],
                1,
            )
        elif name == "moving":
            A = cv.getRotationMatrix2D(
                (79.5, 79.5), 1.5 * np.sin(0.83 * p), 1 + 0.018 * np.sin(0.34 * p)
            )
            A[:, 2] += [3 * np.sin(1.12 * p), 2 * np.cos(0.83 * p)]
            img = cv.warpAffine(img, A, (W, W), borderMode=cv.BORDER_REFLECT_101)
            m = cv.warpAffine(m, A, (W, W), flags=cv.INTER_NEAREST)
            m = np.roll(
                m, (round(np.cos(2.2 * p)), round(np.sin(1.6 * p))), axis=(0, 1)
            )
        elif name == "unseen":
            # Held-out optical blur, moving cast shadow and temporary foreground obstruction.
            img = cv.GaussianBlur(img, (9, 9), 1.65)
            shade = 0.96 - 0.39 * np.exp(
                -(((X - (78 + 62 * np.sin(0.48 * p))) / 23) ** 2)
            )
            img = np.uint8(img * shade[..., None])
            if 15 <= j < 31 or 39 <= j < 48:
                r = int(80 + 31 * np.sin(0.72 * p))
                img[30:127, r - 8 : r + 8] = [88, 87, 95]
                m = m.copy()
                m[30:127, r - 8 : r + 8] = 0
        else:
            raise ValueError(name)
        seq.append(img)
        mseq.append(m)
    return np.stack(seq), np.stack(mseq)


def process(job):
    cv.setNumThreads(1)
    root, i = job
    f = root / "features" / f"{i:03d}.npz"
    if f.exists():
        return
    a = dict(np.load(root / "replay" / f.name))
    obs = [
        extract(*disturb(a["frames"], (a["ids"] > 0).astype("uint8"), i, q))
        for q in (VIEWS if i >= 168 else VIEWS[:3])
    ]
    if i < 168:
        obs.append(np.full_like(obs[0], np.nan))
    y = truth(a["ids"], a["flow"], a["valid"])
    with f.with_suffix(".part").open("wb") as out:
        np.savez(out, x=np.stack(obs), y=y, params=a["params"])
    f.with_suffix(".part").replace(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    (a.root / "features").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(process, [(a.root, i) for i in range(240)])):
            if i % 12 == 11:
                print(i + 1, flush=True)
    data = [dict(np.load(a.root / "features" / f"{i:03d}.npz")) for i in range(240)]
    np.savez_compressed(
        "study_v2/measurements.npz",
        x=np.stack([d["x"] for d in data]),
        y=np.stack([d["y"] for d in data]),
        views=VIEWS,
    )
    pd.DataFrame(
        [dict(id=i, **json.loads(str(d["params"]))) for i, d in enumerate(data)]
    ).to_csv("study_v2/cameras.csv", index=False)
