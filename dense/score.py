"""Final test rows at a motion-level unit of analysis, with a paired motion bootstrap."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .flow import blend, ROOT
from .cache import VIEWS

METHODS = ["DIS", "fine", "shape", "coarse", "blend"]
DOMAINS = ["all", "hand", "fast_hand", "fast", "near_static"]
TASKS = ["flap", "rock", "both"]


def evaluate(root):
    rows = []
    for i in range(168, 240):
        with np.load(root / "dense" / f"{i:03d}.npz") as f:
            x, c, y, h = [f[k] for k in "xcyh"]
        assert np.isfinite(x).all() and np.isfinite(c).all()
        p = np.concatenate([c, blend(x, c)[:, None]], axis=1)
        v = np.linalg.norm(y, axis=-1)
        e = np.linalg.norm(p - y[:, None], axis=-1)
        speed = np.linalg.norm(p, axis=-1)
        hand = h[:, 2].astype(bool)
        for j, condition in enumerate(VIEWS):
            for domain, support in zip(
                DOMAINS, [v >= 0, hand, hand & (v > 2), v > 2, v < 0.10]
            ):
                ix = (h[:, 0] == j) & support
                n = ix.sum()
                for k, name in enumerate(METHODS):
                    row = dict(
                        id=i,
                        task=TASKS[i % 3],
                        view=condition,
                        region=domain,
                        method=name,
                        pixels=n,
                        pairs=len(np.unique(h[ix, 1])),
                    )
                    if n > 0:
                        error = e[ix, k]
                        row.update(
                            epe=error.mean(),
                            bad1=(error > 1.0).mean(),
                            mean_speed=speed[ix, k].mean(),
                            true_speed=v[ix].mean(),
                            speed_ratio=speed[ix, k].sum() / v[ix].sum()
                            if v[ix].sum() > 1e-5
                            else np.nan,
                            signed_gain=(p[ix, k] * y[ix]).sum()
                            / np.square(v[ix]).sum()
                            if v[ix].sum() > 1e-5
                            else np.nan,
                        )
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows):
    rng = np.random.default_rng(2197)
    table = []
    for (view, region), data in rows.groupby(["view", "region"], sort=False):
        # Exclude undefined contrasts from the subgroup, keeping identical support for all methods.
        g = data[data.pixels > 0].copy()
        ref = g[g.method == "DIS"].set_index("id").sort_index()
        if not len(ref):
            continue
        indices = rng.integers(len(ref), size=(5000, len(ref)))
        for method in METHODS:
            subset = g[g.method == method].set_index("id").sort_index()
            assert (
                np.array_equal(subset.index, ref.index)
                and (subset.pixels == ref.pixels).all()
            )
            gain = (ref.epe - subset.epe).values
            lo, hi = np.percentile(gain[indices].mean(1), [2.5, 97.5])
            row = dict(
                view=view,
                region=region,
                method=method,
                motions=len(ref),
                pixels=ref.pixels.sum(),
                epe=subset.epe.mean(),
                bad1=subset.bad1.mean(),
                improvement=gain.mean(),
                lo=lo,
                hi=hi,
                pct=100 * gain.mean() / ref.epe.mean(),
                wins=(gain > 0).sum(),
                speed_ratio=subset.speed_ratio.mean(),
                signed_gain=subset.signed_gain.mean(),
                true_speed=subset.true_speed.mean(),
                mean_speed=subset.mean_speed.mean(),
            )
            table.append(row)
    return pd.DataFrame(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    data = evaluate(p.parse_args().root)
    data.to_csv(ROOT / "motion.csv", index=False)
    table = summarize(data)
    table.to_csv(ROOT / "results.csv", index=False)
    print(table[table.method.isin(["DIS", "blend"])].round(4).to_string(index=False))
