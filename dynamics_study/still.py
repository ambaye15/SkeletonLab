"""Static negative controls kept separate from the dynamic evaluation."""

from .observe import extract, disturb, VIEWS
import numpy as np, cv2 as cv, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor


def worker(k):
    root, i = k
    cv.setNumThreads(1)
    with np.load(root / "replay" / f"{i:03d}.npz") as f:
        a = f["frames"][30:31].repeat(60, axis=0)
        m = (f["ids"][30:31] > 0).astype("uint8").repeat(60, axis=0)
    return np.stack([extract(*disturb(a, m, i, c)) for c in VIEWS[:3]])


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        idx = np.r_[0:12, 168:180]
        x = np.stack(list(pool.map(worker, [(Path(sys.argv[1]), i) for i in idx])))
    np.savez_compressed("study_v2/static.npz", x=x, idx=idx)
