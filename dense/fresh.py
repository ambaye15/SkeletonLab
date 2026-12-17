"""Generate new locked test motions separately for an exploratory response to distribution shift."""

from pathlib import Path
import argparse
import cv2 as cv
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from dynamics_study.physics import worker
from dynamics_study.record import capture, binary
from .cache import collect
from .flow import ROOT


def get(job):
    i, root = job
    s = worker((i, root / "rig"))
    if s["passed"]:
        capture(job)
        collect(job)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cv.setNumThreads(1)
    binary()
    for d in ["rig", "replay", "dense"]:
        (a.root / d).mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for s in pool.map(get, [(i, a.root) for i in range(240, 312)]):
            print(s["id"], s["passed"], flush=True)
            rows.append(s)
    pd.DataFrame(rows).to_csv(ROOT / "fresh_physics.csv", index=False)
