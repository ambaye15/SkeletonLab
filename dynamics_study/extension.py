"""Follow-up holdout after discovering that moving occluders defeat the first study."""

import argparse, numpy as np, cv2 as cv, pandas as pd, json
from .observe import X, Y, extract, disturb, truth, VIEWS
from .physics import worker
from .record import capture
from .scene import binary
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

FOLLOW = VIEWS + ["compound"]


def challenge(frames, masks, i, mode):
    if mode in VIEWS:
        return disturb(frames, masks, i, mode)
    # Vary the shape, timing and opacity of structured occlusions.
    g = np.random.default_rng(
        95000 + i + {"vertical": 0, "slant": 1000, "compound": 2000}[mode]
    )
    out = []
    mm = []
    phase = g.uniform(-np.pi, np.pi)
    steps = g.uniform(0.2, 0.7)
    start = g.integers(5, 23)
    end = start + g.integers(16, 32)
    strength = g.uniform(0.12, 0.49)
    sigma = g.uniform(0.75, 1.9)
    width = g.uniform(4, 11)
    col = g.integers(32, 188, 3)
    slope = 0 if mode == "vertical" else g.uniform(-0.43, 0.43)
    if mode == "compound":
        frames, masks = disturb(frames, masks, i, "moving")
        slope = g.choice([-0.58, 0.58])
    for j, (a, m) in enumerate(zip(frames, masks)):
        z = j * 2 * np.pi / 12
        a = cv.GaussianBlur(a, (9, 9), sigma)
        shade = 0.96 - strength * np.exp(
            -(((X - (82 + 61 * np.sin(steps * z + phase))) / 22) ** 2)
        )
        a = a.astype("f") * shade[..., None]
        if mode == "compound":
            a += g.normal(0, 6, (*a.shape[:2], 1)).astype("f")
        m = m.copy()
        if start <= j < end:
            k = (
                (abs(X + slope * (Y - 78) - 80 - 32 * np.sin(phase + 0.72 * z)) < width)
                & (Y > 24)
                & (Y < 132)
            )
            a[k] = col
            m[k] = 0
        a = np.uint8(np.clip(a, 0, 255))
        if mode == "compound":
            a = cv.imdecode(cv.imencode(".jpg", a, [cv.IMWRITE_JPEG_QUALITY, 52])[1], 1)
        out.append(a)
        mm.append(m)
    return np.stack(out), np.stack(mm)


def interpolate(n, m):
    from .observe import one

    gray = [cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in n]
    out = np.full((len(n) - 1, 54), np.nan, "f")
    for t in range(len(out)):
        try:
            out[t] = one(gray[t], gray[t + 1], m[t], m[t + 1])
        except ValueError as e:
            if "Insufficient" not in str(e):
                raise
    ok = np.isfinite(out).all(1)
    if ok.mean() < 0.80:
        raise ValueError("More than 20 percent of the clip is missing")
    for k in range(out.shape[1]):
        out[~ok, k] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), out[ok, k])
    return out, ~ok


def new(arg):
    root, i = arg
    cv.setNumThreads(1)
    f = root / "broad" / f"{i:03d}.npz"
    if f.exists():
        return
    if i >= 240:
        r = worker((i, root / "rig"))
        if not r["passed"]:
            raise ValueError((i, r))
        capture((i, root))
    a = dict(np.load(root / "replay" / f.name))
    modes = FOLLOW if i >= 240 else ["vertical", "slant"]

    def make(still):
        n = a["frames"]
        m = (a["ids"] > 0).astype("uint8")
        if still:
            n, m = [q[30:31].repeat(60, axis=0) for q in (n, m)]
        return [
            np.stack(z)
            for z in zip(*(interpolate(*challenge(n, m, i, k)) for k in modes))
        ]

    x, miss = make(False)
    neg, negmiss = make(True) if i < 12 or 240 <= i < 252 else ([], [])
    y = truth(a["ids"], a["flow"], a["valid"])
    with f.with_suffix(".part").open("wb") as out:
        np.savez(out, x=x, zero=neg, y=y, miss=miss, negmiss=negmiss)
    f.with_suffix(".part").replace(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    root = a.root
    (root / "broad").mkdir(exist_ok=True)
    binary()
    cv.setNumThreads(1)
    for ids, name in [(range(168), "augmentation"), (range(240, 312), "confirm")]:
        with ProcessPoolExecutor(a.workers) as pool:
            for i, _ in enumerate(pool.map(new, [(root, i) for i in ids])):
                if i % 12 == 11:
                    print(name, i + 1, flush=True)
        data = [dict(np.load(root / "broad" / f"{i:03d}.npz")) for i in ids]
        np.savez_compressed(
            "study_v2/" + name + ".npz",
            x=np.stack([z["x"] for z in data]),
            zero=np.stack([z["zero"] for z in data[:12]]),
            y=np.stack([z["y"] for z in data]),
            miss=np.stack([z["miss"] for z in data]),
            negmiss=np.stack([z["negmiss"] for z in data[:12]]),
        )
    df = pd.DataFrame(
        [
            dict(
                **json.loads(str(np.load(root / "rig" / f"{i:03d}.npz")["meta"])),
                **json.loads(str(np.load(root / "replay" / f"{i:03d}.npz")["params"])),
            )
            for i in ids
        ]
    )
    df["split"] = "confirmation"
    df.to_csv("study_v2/confirm.csv", index=False)
