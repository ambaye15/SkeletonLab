"""Synthetic transfer check with frozen seeds, retaining all failures."""

import argparse
import json
from pathlib import Path

import numpy as np

from .robot import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    rows = [simulate(seed=i) for i in range(12)]
    passed = [r for r in rows if r["passed"]]
    report = {
        "attempts": len(rows),
        "passed": len(passed),
        "shape_rmse": float(np.mean([r["shape_rmse"] for r in passed]))
        if passed
        else None,
        "mean_abs_sweep_error_deg": float(
            np.mean([abs(r["realized_sweep_deg"] - r["sweep_deg"]) for r in passed])
        )
        if passed
        else None,
    }
    print(json.dumps(report, indent=2))
    report["synthetic_trials"] = rows
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
