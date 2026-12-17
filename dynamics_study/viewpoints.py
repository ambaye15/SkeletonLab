"""Replay a fixed body and trajectory across three camera azimuths, without corruptions."""

from .scene import render, binary
from .observe import truth, extract
import numpy as np, cv2 as cv, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse

ANGLES = (-45, 0, 45)


def sample(arg):
    root, i = arg
    f = root / "angles" / f"{i}.npz"
    if f.exists():
        return
    cv.setNumThreads(1)
    rig = dict(np.load(root / "rig" / f"{i}.npz"))
    a = []
    b = []
    images = []
    for angle in ANGLES:
        frames, m, u, v, _ = render(rig, i, angle=angle)
        a.append(extract(frames, m))
        b.append(truth(m, u, v))
        images.append(frames[23])
    np.savez_compressed(f, x=a, y=b, images=images)


def analyze():
    import torch
    from .fit import D, infer
    from transfer.support import flag

    torch.set_num_threads(1)
    d = dict(np.load(D / "views.npz"))
    x = d["x"].reshape(-1, 59, 54)
    y = d["y"][:, :, :, 0].astype(float)
    warnings = np.array([flag(u)["warn"] for u in x])
    p = np.where(
        warnings[:, None], infer(x, "broad")[:, :, 0], infer(x, "joint")[:, :, 0]
    ).reshape(y.shape)
    out = pd.read_csv(D / "confirm.csv")[["id", "task"]]
    out["warns"] = warnings.reshape(-1, 3).sum(1)
    out["mean_projected"] = y.mean((1, 2))
    out["mean_gap"] = np.ptp(y, axis=1).mean(1)
    out["invariant_minimax"] = out.mean_gap / 2
    out["adaptive_worst"] = np.max(abs(p - y), axis=1).mean(1)
    out["oracle_mae"] = np.mean(
        abs(y - np.median(y, axis=1, keepdims=True)), axis=(1, 2)
    )
    out["adaptive_mae"] = np.mean(abs(p - y), axis=(1, 2))
    out["bout_range"] = np.ptp(np.median(y, axis=2), axis=1)
    out["front_to_oblique"] = np.mean(abs(y[:, [0, 2]] - y[:, 1:2]), axis=(1, 2))
    out["matched_view_mse"] = np.mean((p - y) ** 2, axis=(1, 2))
    out["target_view_variance"] = y.var(1).mean(1)
    out["target_common_variance"] = y.mean(1).var(1)
    out["target_total_variance"] = y.var((1, 2))
    np.testing.assert_allclose(
        out.target_total_variance, out.target_view_variance + out.target_common_variance
    )
    out.to_csv(D / "viewpoints.csv", index=False)
    print(out.groupby("task").mean().T)
    print(out.mean(numeric_only=True))
    print(
        "Unconstrained beats any invariant by MAE",
        np.sum(out.adaptive_mae < out.oracle_mae),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?")
    a = p.parse_args()
    if a.root:
        (a.root / "angles").mkdir(exist_ok=True)
        binary()
        with ProcessPoolExecutor(6) as pool:
            list(pool.map(sample, [(a.root, i) for i in range(240, 312)]))
        rows = [dict(np.load(a.root / "angles" / f"{i}.npz")) for i in range(240, 312)]
        np.savez_compressed(
            "study_v2/views.npz",
            angles=ANGLES,
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        )
    analyze()
