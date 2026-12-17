"""Collect the two predefined activity panels and find intensity-matched controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .core import catalog

VIEWS = {"clean", "moving", "sensor", "unseen", "compound"}
REFERENCE = "Reference patterns"


def matched(frames):
    """Rank everyday motions by 1-Wasserstein distance on 59 whole-body samples."""
    records = []
    for (seed, posture), g in frames.groupby(["seed", "posture"]):
        if posture == "transfer":
            continue
        curves = {}
        for task, f in g.groupby("task"):
            x = f.whole_p75.to_numpy()
            if len(x) != 59 or not np.isfinite(x).all():
                raise ValueError(
                    f"Missing or duplicate whole-body samples for {seed} {task}"
                )
            curves[task] = np.sort(x)
        for ref in sorted(set(g.loc[g.family == REFERENCE, "task"])):
            a = curves[ref]
            ranked = []
            for task in sorted(set(g.loc[g.family != REFERENCE, "task"])):
                b = curves[task]
                ranked.append((float(np.mean(abs(a - b))), task, b.mean()))
            for rank, (dist, task, mean) in enumerate(sorted(ranked), 1):
                records.append(
                    {
                        "seed": seed,
                        "posture": posture,
                        "reference": ref,
                        "rank": rank,
                        "everyday": task,
                        "whole_w1": dist,
                        "reference_mean": a.mean(),
                        "everyday_mean": mean,
                    }
                )
    return pd.DataFrame(records)


def collect(root, out):
    rows = pd.DataFrame(catalog())
    mechanics = []
    scores = []
    for k in ["A", "B"]:
        d = (
            root / "bench" / k
            if (root / "bench" / k).is_dir()
            else root / ("bench" + k)
        )
        if len(pd.read_csv(d / "failures.csv")):
            raise ValueError(f"Inspect failures before summarizing panel {k}")
        panel = pd.read_csv(d / "scores.csv")
        if (
            len(panel) != len(rows) * 5
            or set(panel.task) != set(rows.task)
            or set(panel["view"]) != VIEWS
            or panel.duplicated(["task", "view"]).any()
            or not np.isfinite(panel[["dis_mae", "switch_mae"]]).all().all()
        ):
            raise ValueError(f"Invalid two-panel study at {d}")
        panel["case"] = k + "/" + panel["case"]
        scores.append(panel)
        for task in rows.task:
            m = json.loads(
                (root / "panel" / k / task / "metadata.json").read_text(encoding="utf8")
            )
            if (
                not m["passed"]
                or m["task"] != task
                or set(panel.loc[panel.task == task, "seed"]) != {m["seed"]}
            ):
                raise ValueError(f"Inconsistent trial {k}/{task}")
            mechanics.append(
                {
                    "case": k + "/" + task,
                    "task": task,
                    "seed": m["seed"],
                    "side": m["side"],
                    "yaw": m["camera"]["yaw"],
                    "appearance": m["camera"]["appearance"],
                    **m["mechanics"],
                }
            )
    scores = pd.concat(scores, ignore_index=True)
    regions = pd.read_csv(root / "regions/clips.csv")
    frames = pd.read_csv(root / "regions/frames.csv")
    if (
        len(regions) != len(rows) * 2
        or set(scores.case) != set(regions.case)
        or set(regions.case) != set(frames.case)
    ):
        raise ValueError("Missing regional measurements")
    controls = matched(frames)
    scopes = {
        "everyday": scores.family != REFERENCE,
        "reference": scores.family == REFERENCE,
        "all": scores.family.notna(),
    }
    results = []
    for label, keep in scopes.items():
        for panel in ["both", "A", "B"]:
            subset = (
                scores[keep]
                if panel == "both"
                else scores[keep & scores.case.str.startswith(panel + "/")]
            )
            for view in ["pooled", "clean", "sensor", "moving", "unseen", "compound"]:
                d = subset if view == "pooled" else subset[subset["view"] == view]
                results.append(
                    {
                        "scope": label,
                        "panel": panel,
                        "view": view,
                        "cases": len(d),
                        "warnings": d.warn.sum(),
                        "adaptive_wins": int((d.switch_mae < d.dis_mae).sum()),
                        "dis_mae": d.dis_mae.mean(),
                        "adaptive_mae": d.switch_mae.mean(),
                        "adaptive_minus_dis": (d.switch_mae - d.dis_mae).mean(),
                    }
                )
    out.mkdir(parents=True, exist_ok=False)
    for name, table in {
        "by_view": pd.DataFrame(results),
        "matched_controls": controls,
        "mechanics": pd.DataFrame(mechanics),
        "catalog": rows,
        "scores": scores,
        "regions": regions,
        "sequence_segments": pd.read_csv(root / "segment_scores/segments.csv"),
    }.items():
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    print(pd.DataFrame(results).head(6).to_string(index=False))
    print(controls[controls["rank"] == 1].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.root, args.output)


if __name__ == "__main__":
    main()
