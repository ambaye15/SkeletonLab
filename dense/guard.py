"""Post hoc support check for background texture, tested on new synthetic seeds only."""

from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
from functools import lru_cache
from .flow import ROOT, fields, blend
from .cache import VIEWS, PAIRS


def freeze(root):
    low = np.inf
    high = -np.inf
    for i in range(132):
        with np.load(root / "dense" / f"{i:03d}.npz") as f:
            v = f["x"][:, 7]
            low = min(low, v.min())
            high = max(high, v.max())
    (ROOT / "support.json").write_text(json.dumps([float(low), float(high)]) + "\n")


@lru_cache(None)
def bounds():
    return json.loads((ROOT / "support.json").read_text())


def use_coarse(x):
    lo, hi = bounds()
    quality = x[..., 7]
    return (quality < lo) | (quality > hi)


def guarded_pair(a, b, ma, mb):
    """Fixed camera only. Return displacement on the observed source and a fallback flag."""
    x, c = fields(a, b, ma, mb)
    outside = bool(use_coarse(x[0, 0]))
    u = np.full(a.shape[:2] + (2,), np.nan, dtype="f")
    ix = ma > 0
    u[ix] = c[ix][:, 3] if outside else blend(x[ix], c[ix])
    return u, outside


def assess(fresh):
    rows = []
    meta = pd.read_csv(ROOT / "fresh_physics.csv")
    assert set(meta.id) == set(range(240, 312))
    for i in meta[meta.passed].id:
        with np.load(fresh / "dense" / f"{i:03d}.npz") as f:
            x, c, y, h = [f[k] for k in "xcyh"]
        out = use_coarse(x)
        learned = blend(x, c)
        guarded = np.where(out[:, None], c[:, 3], learned)
        v = np.linalg.norm(y, axis=-1)
        for j, view in enumerate(VIEWS):
            frame_flags = []
            for t in PAIRS:
                flags = np.unique(out[(h[:, 0] == j) & (h[:, 1] == t)])
                assert len(flags) == 1
                frame_flags.append(flags.item())
            for region, sub in [
                ("all", v >= 0),
                ("fast_hand", (v > 2) & h[:, 2].astype(bool)),
                ("near_static", v < 0.10),
            ]:
                support = (h[:, 0] == j) & sub
                for method, p in [
                    ("DIS", c[:, 0]),
                    ("coarse", c[:, 3]),
                    ("blend", learned),
                    ("guarded", guarded),
                ]:
                    rows.append(
                        dict(
                            id=i,
                            view=view,
                            region=region,
                            method=method,
                            eligible=support.sum(),
                            fallback_pairs=sum(frame_flags),
                            epe=np.linalg.norm((p - y)[support], axis=-1).mean()
                            if support.any()
                            else np.nan,
                            speed_ratio=np.linalg.norm(p[support], axis=-1).sum()
                            / v[support].sum()
                            if v[support].sum() > 0
                            else np.nan,
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "fresh.csv", index=False)
    print(
        d.groupby(["region", "view", "method"])
        .agg(
            epe=("epe", "mean"),
            gain=("speed_ratio", "mean"),
            fallback=("fallback_pairs", "sum"),
            n=("epe", "count"),
        )
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "assess"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.root)
    else:
        assess(a.root)
