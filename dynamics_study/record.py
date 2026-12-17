"""Synthetic studio recording cache. Store working arrays locally for alternative measurements."""

from pathlib import Path
import json, argparse
import numpy as np, cv2 as cv
from concurrent.futures import ProcessPoolExecutor
from .scene import render, binary


def capture(arg):
    i, root = arg
    f = root / "replay" / f"{i:03d}.npz"
    if f.exists():
        return
    rig = dict(np.load(root / "rig" / f.name))
    if not json.loads(str(rig["meta"]))["passed"]:
        return
    frames, m, flow, valid, params = render(rig, i)
    with f.with_suffix(".part").open("wb") as p:
        np.savez(
            p, frames=frames, ids=m, flow=flow, valid=valid, params=json.dumps(params)
        )
    f.with_suffix(".part").replace(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    (a.root / "replay").mkdir(parents=True, exist_ok=True)
    binary()
    cv.setNumThreads(1)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(capture, [(i, a.root) for i in range(240)])):
            if i % 20 == 19:
                print(i + 1, flush=True)
