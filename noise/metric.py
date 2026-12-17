"""Two-sample comparison on paired pose and flow summaries. Independent unit = participant or simulation seed."""

import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from .features import P, F


def grouped(x, column):
    return [g[P + F].to_numpy(float) for _, g in x.groupby(column, sort=True)]


def weights(groups):
    return np.concatenate([np.full(len(g), 1 / (len(g) * len(groups))) for g in groups])


def scale_for(groups, mode="joint"):
    # Equal participant second moments. Fit on training people only.
    x = np.vstack(groups)
    w = weights(groups)
    sd = np.sqrt(w @ ((x - w @ x) ** 2))
    if (sd < 1.0e-7).any():
        raise ValueError("Insufficient feature spread")
    share = {"joint": 0.5, "pose": 1.0, "flow": 0.0}[mode]
    return (
        np.sqrt(
            np.r_[
                np.full(len(P), share / len(P)), np.full(len(F), (1 - share) / len(F))
            ]
        )
        / sd
    )


def kernel(a, b, scale):
    d2 = cdist(a * scale, b * scale, "sqeuclidean")
    return sum(np.exp(-d2 / (2 * s * s)) for s in (0.75, 1.5, 3.0)) / 3


def cross(x, y, scale):
    return float(weights(x) @ kernel(np.vstack(x), np.vstack(y), scale) @ weights(y))


def same(x, scale, corrected):
    k = kernel(np.vstack(x), np.vstack(x), scale)
    w = weights(x)
    if not corrected:
        return float(w @ k @ w)
    if len(x) < 2:
        raise ValueError("Need at least two independent units in each population")
    unit = np.repeat(np.arange(len(x)), list(map(len, x)))
    k[unit[:, None] == unit[None, :]] = 0.0
    return float(w @ k @ w * len(x) / (len(x) - 1))


def compare(x, y, scale, corrected=False):
    # U estimate is for squared population discrepancy. Keep any negative values.
    return (
        same(x, scale, corrected) + same(y, scale, corrected) - 2 * cross(x, y, scale)
    )


def rank_styles(people, sim, mode="joint"):
    scale = scale_for(people, mode)
    real_self = same(people, scale, True)
    entries = []
    for style, rows in sim.groupby("style", sort=True):
        passed = rows[rows.accepted]
        groups = grouped(passed, "seed")
        nb = rows.seed.nunique()
        u = (
            (real_self + same(groups, scale, True) - 2 * cross(people, groups, scale))
            if len(groups) > 1
            else np.nan
        )
        entries.append(
            dict(
                style=style,
                valid=len(groups),
                attempted=nb,
                eligible=len(groups) == nb,
                training_u2=u,
            )
        )
    table = pd.DataFrame(entries).sort_values("training_u2")
    choice = table.query("eligible").iloc[0]["style"]
    return choice, table, scale


def heldout(test, sim, chosen, scale):
    # Keep exactly the same seeds for all comparators and all three camera views for each seed.
    tag = ["constant", "studio", chosen]
    ok = sim[sim.accepted]
    good = sorted(
        set.intersection(*[set(ok.loc[ok["style"] == k, "seed"]) for k in tag])
    )
    if len(good) < 2:
        raise ValueError("Too few common test seeds")
    out = {
        "common": len(good),
        "chosen_valid": ok[ok["style"] == chosen].seed.nunique(),
    }
    for key, label in zip(["constant", "studio", "selected"], tag):
        q = grouped(ok[(ok["style"] == label) & ok.seed.isin(good)], "seed")
        out[key] = float(np.sqrt(max(0.0, compare(test, q, scale))))
    return out
