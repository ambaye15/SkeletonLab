"""Small fixed-seed mechanical audit of the timing-to-motion interface."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .model import schedule
from .simulate import simulate


def run(path):
    rows = []
    with TemporaryDirectory() as tmp:
        for seed, first in [(42, "rock"), (43, "flap"), (44, "both")]:
            events = schedule(n=8, seed=seed, first=first)
            if seed == 42:
                path.parent.mkdir(parents=True, exist_ok=True)
                (path.parent / "example.json").write_text(
                    json.dumps(events, indent=2) + "\n"
                )
            outcomes = simulate(events, Path(tmp) / str(seed), save_arrays=False)
            for e, r in zip(events, outcomes, strict=True):
                rows.append({**e, **r})
    accepted = [r for r in rows if r["passed"]]
    diff = [
        abs(r["command_hz"] - r["spine_pitch_peak_hz"])
        for r in accepted
        if r["spine_pitch_peak_hz"] is not None
    ]
    report = {
        "attempted": len(rows),
        "passed": len(accepted),
        "command_to_spine_pitch_mae_hz": float(np.mean(diff)) if diff else None,
        "pitch_assessed": len(diff),
        "window_counts": {
            k: sum(r["window"] == k for r in rows) for k in ["padded", "grid", "capped"]
        },
        "maximum_rms_angle_deg": max((r["max_rms"] for r in accepted), default=None),
        "trials": [
            {
                k: r[k]
                for k in (
                    "task",
                    "motor_seed",
                    "window",
                    "simulation_s",
                    "command_hz",
                    "spine_pitch_peak_hz",
                    "passed",
                )
            }
            for r in rows
        ],
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)
