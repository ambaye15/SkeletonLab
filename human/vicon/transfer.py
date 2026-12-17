"""Compare two actual robot movements against held-out normalized profiles."""

import argparse
import json
from pathlib import Path

import numpy as np

from .profile import KNOT, fit, read
from .robot import simulate


def compare(path):
    pid, seconds, peak, shape = read(path)
    methods = ("sine", "learned")
    trials = []
    for person in np.unique(pid):
        train = pid != person
        fitted = fit(seconds[train], peak[train], shape[train])
        means = np.array(fitted["mean"])
        # Set latent covariance to zero for paired tests of mean trajectories.
        # Both use the same training-based duration and excursion.
        row = {}
        for name in methods:
            loc = means.copy()
            if name == "sine":
                loc[2:] = np.sin(np.pi * KNOT[1:-1]) ** 2
            model = {"mean": loc, "cov": np.zeros((len(loc), len(loc)))}
            result = simulate(seed=13, model=model, include_profile=True)
            if result["passed"]:
                pred = np.array(result["simulated_profile"])
                row[name] = float(
                    np.sqrt(np.mean((shape[~train] - pred) ** 2, axis=1)).mean()
                )
        trials.append(row)
    both = [r for r in trials if len(r) == 2]
    return {
        "participants": len(trials),
        "paired_passes": len(both),
        "passed": {k: sum(k in r for r in trials) for k in methods},
        "mean_rmse": {
            k: float(np.mean([r[k] for r in both])) if both else None for k in methods
        },
        "wins": sum(r["learned"] < r["sine"] for r in both),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    report = compare(a.path)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
