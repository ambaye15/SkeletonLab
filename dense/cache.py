"""Prepare fixed pairs from the synthetic replay. Do not put the cache in a release."""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
from dynamics_study.observe import GRID, disturb
from .flow import fields

PAIRS = [4, 13, 20, 28, 35, 43, 51]
VIEWS = ["clean", "sensor", "unseen"]


def hand(b):
    # Hands, plus the 16 finger segments. Extra IDs 32-35 are eyes.
    return (b == 6) | (b == 9) | ((16 <= b) & (b < 32))


def collect(job):
    cv.setNumThreads(1)
    i, root = job
    f = root / "dense" / f"{i:03d}.npz"
    if f.exists():
        return
    a = dict(np.load(root / "replay" / f.name))
    rng = np.random.default_rng(1822 + i)
    blocks = []
    for k, name in enumerate(VIEWS if i >= 168 else VIEWS[:2]):
        img, masks = disturb(a["frames"], (a["ids"] > 0).astype("uint8"), i, name)
        for t in PAIRS:
            truth = a["flow"][t]
            x, c = fields(*img[t : t + 2], *masks[t : t + 2])
            valid = a["valid"][t] > 0
            # In the stress condition the added screen physically hides parts of the subject.
            # Exclude its rectangle at source and at the true destination, independent of model output.
            if name == "unseen":
                occ = ((a["ids"][t + 1] > 0) & (masks[t + 1] == 0)).astype("uint8")
                # The occluder spans y=[30,127) and a 16-pixel strip, including any silhouette edge.
                if 15 <= t + 1 < 31 or 39 <= t + 1 < 48:
                    phase = np.random.default_rng(43000 + i).uniform(0, np.pi * 2)
                    r = int(
                        80 + 31 * np.sin(0.72 * (phase + 2 * np.pi * ((t + 1) / 12.0)))
                    )
                    occ[30:127, r - 8 : r + 8] = 1
                valid &= (masks[t] > 0) & (
                    cv.remap(occ, GRID + truth, None, cv.INTER_NEAREST) == 0
                )
            idx = np.flatnonzero(valid)
            # Uniform foreground sample in training only. Validation and test retain all eligible pixels.
            if i < 132:
                idx = rng.choice(idx, min(len(idx), 320), replace=False)
            yy, xx = np.unravel_index(idx, valid.shape)
            ix = (yy, xx)
            meta = np.stack(
                [np.full(len(yy), k), np.full(len(yy), t), hand(a["ids"][t][ix])],
                axis=1,
            )
            blocks.append((x[ix], c[ix], truth[ix], meta.astype("uint8")))
    with f.with_suffix(".part").open("wb") as dest:
        np.savez(
            dest, **{s: np.concatenate(lst) for s, lst in zip("xcyh", zip(*blocks))}
        )
    f.with_suffix(".part").replace(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    (args.root / "dense").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for j, _ in enumerate(pool.map(collect, [(i, args.root) for i in range(240)])):
            if j % 12 == 11:
                print(j + 1, flush=True)
