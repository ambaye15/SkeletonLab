"""Compare prepared DIS and the frozen adaptive intensity estimator on paired views."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import BadZipFile

import cv2 as cv
import numpy as np
import pandas as pd

from dynamics_study.extension import FOLLOW, challenge
from dynamics_study.observe import extract, truth

KEYS = ["case", "task", "seed", "family", "posture", "view"]
AUDIT = ["warn", "selection", "clipped_share", "threshold", "nearest_rms"]
METRICS = [
    "mean",
    "sd",
    "mae",
    "bias",
    "rmse",
    "p95_error",
    "median_error",
    "sd_error",
    "correlation",
    "gain",
]
VALUES = [
    "reference_mean",
    "reference_sd",
    *[f"{m}_{k}" for m in ("dis", "switch") for k in METRICS],
    "delta_mae",
]
SCORE = [*KEYS, "pairs", *AUDIT, *VALUES]
TRACE = [
    *KEYS,
    "pair",
    "time_s",
    "reference",
    "dis",
    "switch",
    "dis_error",
    "switch_error",
]
FAILURE = [*KEYS, "stage", "error"]
# Keep file, array and inference errors visible while allowing other views to run.
CASE_ERRORS = (
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    RuntimeError,
    OSError,
    EOFError,
    BadZipFile,
    cv.error,
    AssertionError,
)


def initialize():
    import torch

    torch.set_num_threads(1)
    cv.setNumThreads(1)


def discover(root):
    """Also find incomplete exports, so a missing reference or metadata is visible."""
    return sorted(
        {
            p.parent
            for name in ("reference.npz", "metadata.json")
            for p in root.rglob(name)
        }
    )


def metadata(folder, case):
    data = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    for key in ("task", "family", "posture"):
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a nonempty {key}")
        case[key] = value
    if type(data["seed"]) is not int or data["seed"] < 0:
        raise ValueError("Expected a nonnegative integer seed")
    case["seed"] = data["seed"]
    if data["passed"] is not True:
        raise ValueError("Motion did not pass the mechanical audit")


def reference(path):
    with np.load(path, allow_pickle=False) as a:
        frames, ids, u, v = (a[key] for key in ("clean", "ids", "flow", "valid"))
    if (
        frames.shape != (60, 160, 160, 3)
        or frames.dtype != np.uint8
        or ids.shape != frames.shape[:3]
        or ids.dtype != np.uint8
        or u.shape != (59, 160, 160, 2)
        or v.shape != u.shape[:-1]
    ):
        raise ValueError(
            "Expected 60 square 160 px BGR frames and IDs, and 59 flow and visibility arrays"
        )
    masks = (ids > 0).astype(np.uint8)
    valid = (v > 0) & (masks[:-1] > 0)
    if (
        not np.isfinite(v).all()
        or not valid.any((1, 2)).all()
        or not np.isfinite(u[valid]).all()
    ):
        raise ValueError("Missing or nonfinite visible person flow")
    y = truth(ids, u, valid)[:, 0].astype(float)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite reference")
    return frames, masks, y


def metrics(y, p):
    """All moments use equal time weights. An undefined correlation or gain is blank."""
    d = p - y
    a = y - y.mean()
    b = p - p.mean()
    sy, sp = y.std(), p.std()
    return {
        "mean": p.mean(),
        "sd": sp,
        "mae": abs(d).mean(),
        "bias": d.mean(),
        "rmse": np.sqrt(np.mean(d * d)),
        "p95_error": np.quantile(abs(d), 0.95),
        "median_error": abs(np.median(p) - np.median(y)),
        "sd_error": abs(sp - sy),
        "correlation": np.mean(a * b) / (sy * sp) if min(sy, sp) > 1e-12 else np.nan,
        "gain": np.mean(a * b) / sy**2 if sy > 1e-12 else np.nan,
    }


def evaluate(case, frames, masks, y):
    from dynamics_study.__main__ import measure

    # The same seed gives the same perturbation parameters across tasks.
    observed, mask = challenge(frames, masks, case["seed"], case["view"])
    outputs, check = measure(extract(observed, mask))
    row = {
        **case,
        "pairs": len(y),
        **{k: check[k] for k in AUDIT},
        "reference_mean": y.mean(),
        "reference_sd": y.std(),
    }
    trace = {
        **case,
        "pair": np.arange(len(y)),
        "time_s": np.arange(len(y)) / 12.0,
        "reference": y,
    }
    for method, key in (("dis", "raw"), ("switch", "switch")):
        p = np.asarray(outputs[key][:, 0], dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError(f"Missing or nonfinite {method} estimates")
        row.update({f"{method}_{k}": v for k, v in metrics(y, p).items()})
        trace[method] = p
        trace[method + "_error"] = p - y
    row["delta_mae"] = row["switch_mae"] - row["dis_mae"]
    return row, pd.DataFrame(trace, columns=TRACE)


def worker(job):
    folder, root, views = job
    case = {"case": folder.relative_to(root).as_posix()}
    rows, traces, errors = [], [], []
    stage = "metadata"
    try:
        metadata(folder, case)
        stage = "reference"
        frames, masks, y = reference(folder / "reference.npz")
    except CASE_ERRORS as exc:
        for view in views:
            errors.append(
                {
                    **case,
                    "view": view,
                    "stage": stage,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        return rows, traces, errors
    for view in views:
        sample = {**case, "view": view}
        try:
            row, trace = evaluate(sample, frames, masks, y)
            rows.append(row)
            traces.append(trace)
        except CASE_ERRORS as exc:
            errors.append(
                {
                    **sample,
                    "stage": "measurement",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return rows, traces, errors


def summarize(df):
    """One contribution per complete clip/view. Both methods share the denominator."""
    ok = df[df["pairs"].notna()]
    means = {k: ok[k].mean() if len(ok) else np.nan for k in VALUES}
    return {
        "attempted": len(df),
        "n": len(ok),
        "failed": len(df) - len(ok),
        "clips": ok["case"].nunique(),
        "tasks": ok["task"].nunique(),
        "seeds": ok["seed"].nunique(),
        "warnings": int(ok["warn"].sum()),
        "switch_lower_mae": int((ok["delta_mae"] < 0).sum()),
        "dis_correlations": ok["dis_correlation"].count(),
        "switch_correlations": ok["switch_correlation"].count(),
        **means,
    }


def tables(scores, failures):
    # Add failures before grouping so groups with no successful measurements remain visible.
    failed = failures[KEYS].copy()
    df = pd.concat([scores, failed], ignore_index=True) if len(failed) else scores
    overall = pd.DataFrame([summarize(df)])
    by_view = pd.DataFrame(
        [{"view": v, **summarize(g)} for v, g in df.groupby("view", sort=False)]
    )
    groups = []
    for key in ("family", "posture", "task"):
        for group, g in df.groupby(key, dropna=False):
            label = {"group_type": key, "group": group}
            groups.append({**label, "view": "all", **summarize(g)})
            for view, h in g.groupby("view", sort=False):
                groups.append({**label, "view": view, **summarize(h)})
    return overall, by_view, pd.DataFrame(groups)


def run(root, out, workers=3, views=FOLLOW):
    root = Path(root)
    out = Path(out)
    if not root.is_dir():
        raise ValueError(f"Missing input directory {root}")
    if (
        workers < 1
        or not views
        or len(set(views)) != len(views)
        or not set(views) <= set(FOLLOW)
    ):
        raise ValueError("Use positive workers and unique supported views")
    folders = discover(root)
    if not folders:
        raise ValueError("No reference.npz or metadata.json exports found")
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    jobs = [(folder, root, tuple(views)) for folder in folders]
    rows, traces, errors = [], [], []

    def collect(results):
        for i, (r, t, e) in enumerate(results, 1):
            rows.extend(r)
            traces.extend(t)
            errors.extend(e)
            if i % 10 == 0 or i == len(jobs):
                print(
                    f"{i}/{len(jobs)} exports, {len(rows)} paired views, {len(errors)} failures",
                    flush=True,
                )

    if workers == 1 or len(jobs) == 1:
        initialize()
        collect(map(worker, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), initializer=initialize
        ) as pool:
            collect(pool.map(worker, jobs))
    scores = pd.DataFrame(rows, columns=SCORE)
    failures = pd.DataFrame(errors, columns=FAILURE)
    trace = (
        pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(columns=TRACE)
    )
    overall, by_view, by_group = tables(scores, failures)
    for name, table in (
        ("scores", scores),
        ("warnings", scores.loc[scores["warn"].eq(True), [*KEYS, *AUDIT]]),
        ("traces", trace),
        ("failures", failures),
        ("summary", overall),
        ("by_view", by_view),
        ("by_group", by_group),
    ):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    print(
        by_view[
            [
                "view",
                "attempted",
                "n",
                "failed",
                "warnings",
                "dis_mae",
                "switch_mae",
                "delta_mae",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    if errors:
        print(f"See {out / 'failures.csv'} for missing pairs")
    return len(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--views", nargs="+", choices=FOLLOW, default=FOLLOW)
    args = p.parse_args()
    try:
        errors = run(args.root, args.output, args.workers, args.views)
    except (OSError, ValueError) as err:
        p.error(str(err))
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
