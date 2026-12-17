"""A separate analysis of the first 24, subsequent 48 and combined 72 motion seeds."""

from .flow import ROOT
import numpy as np
import pandas as pd


def summary():
    d = pd.read_csv(ROOT / "fresh.csv")
    rng = np.random.default_rng(8916)
    results = []
    for key, sub in [
        ("initial_24", d[d.id < 264]),
        ("extension_48", d[d.id >= 264]),
        ("combined_72", d),
    ]:
        for (view, region), g in sub.groupby(["view", "region"]):
            wide = g.pivot(index="id", columns="method", values="epe").dropna()
            if wide.empty:
                continue
            flags = g[g.method == "guarded"].fallback_pairs.sum()
            draws = rng.integers(len(wide), size=(5000, len(wide)))
            for baseline in ["DIS", "blend"]:
                delta = (wide[baseline] - wide.guarded).values
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                results.append(
                    dict(
                        group=key,
                        view=view,
                        region=region,
                        motions=len(wide),
                        baseline=baseline,
                        epe=wide[baseline].mean(),
                        guarded_epe=wide.guarded.mean(),
                        improvement=delta.mean(),
                        lo=lo,
                        hi=hi,
                        fallback_pairs=flags,
                    )
                )
    return pd.DataFrame(results)


if __name__ == "__main__":
    d = summary()
    d.to_csv(ROOT / "guard_summary.csv", index=False)
    print(d[d.group == "combined_72"].round(4).to_string(index=False))
