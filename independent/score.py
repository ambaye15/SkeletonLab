"""Score trial-level flow against two UTD-MHAD sensors with no fitted time registration."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

GRID = np.linspace(0.0, 100.0, 201)
BOOT = 10000
CONDITIONS = ("clean", "stress", "uncorrected")
DIRECTIONS = {24: (1,), 25: (-1,), 27: (-1, 1)}


def phase(values, midpoint=True):
    """Input samples span the same segmented trial. Rates use interval midpoints."""
    n = len(values)
    pos = (np.arange(n) + 0.5) * 100 / n if midpoint else np.linspace(0, 100, n)
    if n < 5 or not np.isfinite(values).all():
        raise ValueError(
            "Unexpected incomplete series. Report coverage before analysis."
        )
    return gaussian_filter1d(np.interp(GRID, pos, values), sigma=7, mode="nearest")


def center(x):
    w = np.abs(x)
    if w.sum() <= 0:
        raise ValueError("No motion")
    return np.average(GRID, weights=w)


def peak(speed, direction):
    if np.max(speed * direction) <= 0:
        raise ValueError("No matching movement")
    return GRID[np.argmax(speed * direction)]


def corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        raise ValueError("Constant profile")
    return np.corrcoef(x, y)[0, 1]


def excursion(positions):
    return np.diff(np.percentile(positions, [5, 95]))[0]


def load(cache):
    trials = []
    events = []
    profiles = {}
    for action, directions in DIRECTIONS.items():
        for subject in range(1, 9):
            for rep in range(1, 5):
                key = f"a{action}_s{subject}_t{rep}"
                if key == "a27_s8_t4":
                    continue
                with np.load(cache / (key + ".npz")) as z:
                    hip = phase(np.diff(z["hip"]))
                    gyro = phase(z["gyro"], False)
                    row = {
                        "trial": key,
                        "subject": subject,
                        "action": action,
                        "rep": rep,
                        "rgb_frames": len(z["clean"]) + 1,
                        "avi_fps": float(z["fps"]),
                        "kinect_samples": len(z["hip"]),
                        "imu_samples": len(z["gyro"]),
                        "kinect_excursion": excursion(z["hip"]),
                        "gyro_center_pp": center(gyro),
                    }
                    profiles[key] = {"hip": hip, "gyro": gyro}
                    for c in CONDITIONS:
                        v = phase(z[c])
                        profiles[key][c] = v
                        if c != "uncorrected":
                            row[c + "_fitted"] = int(z[c + "_fitted"])
                            row[c + "_failed"] = int(z[c + "_failed"])
                        px = excursion(np.r_[0.0, np.cumsum(z[c])])
                        row.update(
                            {
                                c + "_excursion_px": px,
                                c + "_center_pp": center(v),
                                c + "_kinect_r": corr(v, hip),
                                c + "_gyro_r": corr(abs(v), gyro),
                                c + "_gyro_center_abs_pp": abs(
                                    center(v) - center(gyro)
                                ),
                            }
                        )
                    trials.append(row)
                    for direction in directions:
                        e = {
                            "trial": key,
                            "subject": subject,
                            "action": action,
                            "rep": rep,
                            "event": "up" if direction > 0 else "down",
                            "kinect_peak_pp": peak(hip, direction),
                        }
                        for c in CONDITIONS:
                            e[c + "_peak_pp"] = peak(profiles[key][c], direction)
                            e[c + "_bias_pp"] = e[c + "_peak_pp"] - e["kinect_peak_pp"]
                            e[c + "_abs_pp"] = abs(e[c + "_bias_pp"])
                        events.append(e)
    return pd.DataFrame(trials), pd.DataFrame(events), profiles


def controls(t, e, p):
    for i, row in e.iterrows():
        group = e[(e.action == row.action) & (e.event == row.event)]
        # Person-disjoint action/event timing prior.
        baseline = group[group.subject != row.subject].kinect_peak_pp.median()
        e.loc[i, "prior_abs_pp"] = abs(baseline - row.kinect_peak_pp)
        # Exploratory global RGB delay. Fit only on original video of OTHER people.
        delay = e[e.subject != row.subject].clean_bias_pp.median()
        e.loc[i, "other_people_delay_pp"] = delay
        # Average over every wrong repetition for the same participant and action.
        wrong = group[
            (group.subject == row.subject) & (group.rep != row.rep)
        ].kinect_peak_pp
        for c in CONDITIONS:
            estimate = row[c + "_peak_pp"] - delay
            e.loc[i, c + "_adjusted_abs_pp"] = abs(estimate - row.kinect_peak_pp)
            e.loc[i, c + "_adjusted_wrong_abs_pp"] = np.mean(abs(wrong - estimate))
            e.loc[i, c + "_wrong_abs_pp"] = np.mean(abs(wrong - row[c + "_peak_pp"]))
    for i, row in t.iterrows():
        train = t[t.subject != row.subject]
        prior = train[train.action == row.action].kinect_excursion.median()
        scale = np.median(train.kinect_excursion / train.clean_excursion_px)
        wrong = t[
            (t.action == row.action) & (t.subject == row.subject) & (t.rep != row.rep)
        ]
        t.loc[i, "prior_excursion_ape_pct"] = 100 * abs(
            prior / row.kinect_excursion - 1
        )
        t.loc[i, "prior_gyro_center_abs_pp"] = abs(
            train[train.action == row.action].gyro_center_pp.median()
            - row.gyro_center_pp
        )
        t.loc[i, "training_scale"] = scale
        for c in CONDITIONS:
            t.loc[i, c + "_excursion_ape_pct"] = 100 * abs(
                scale * row[c + "_excursion_px"] / row.kinect_excursion - 1
            )
            v = p[row.trial][c]
            t.loc[i, c + "_wrong_kinect_r"] = np.mean(
                [corr(v, p[k]["hip"]) for k in wrong.trial]
            )
            t.loc[i, c + "_wrong_gyro_r"] = np.mean(
                [corr(abs(v), p[k]["gyro"]) for k in wrong.trial]
            )
            t.loc[i, c + "_wrong_gyro_center_abs_pp"] = np.mean(
                abs(wrong.gyro_center_pp - row[c + "_center_pp"])
            )
    metrics = [c for c in e if c.endswith(("_abs_pp", "_bias_pp"))]
    t = t.merge(
        e.groupby("trial", as_index=False)[metrics].mean(),
        on="trial",
        validate="one_to_one",
    )
    t["camera_gain_pp"] = t.uncorrected_abs_pp - t.stress_abs_pp
    t["camera_gain_r"] = t.stress_kinect_r - t.uncorrected_kinect_r
    t["paired_change_abs_pp"] = t.stress_abs_pp - t.clean_abs_pp
    t["paired_prior_gain_pp"] = t.prior_abs_pp - t.clean_abs_pp
    for c in CONDITIONS:
        t[c + "_paired_repeat_gain_pp"] = t[c + "_wrong_abs_pp"] - t[c + "_abs_pp"]
        t[c + "_adjusted_repeat_gain_pp"] = (
            t[c + "_adjusted_wrong_abs_pp"] - t[c + "_adjusted_abs_pp"]
        )
        t[c + "_adjusted_prior_gain_pp"] = t.prior_abs_pp - t[c + "_adjusted_abs_pp"]
        t[c + "_paired_gyro_gain_r"] = t[c + "_gyro_r"] - t[c + "_wrong_gyro_r"]
    return t, e


def interval(x, idx):
    result = [x.mean(), *np.quantile(x[idx].mean(axis=1), [0.025, 0.975])]
    return dict(zip(["mean", "lo", "hi"], [round(float(v), 6) for v in result]))


def summarize(t):
    cols = [
        c
        for c in t
        if c.endswith(("_abs_pp", "_bias_pp", "_r", "_ape_pct", "_gain_pp"))
    ]
    out = {}
    for name, data in [("all", t), *list(t.groupby("action"))]:
        subject = data.groupby("subject")[cols].mean()
        idx = np.random.default_rng(704).integers(
            0, len(subject), size=(BOOT, len(subject))
        )
        out[str(name)] = {
            "subjects": len(subject),
            "trials": len(data),
            **{k: interval(subject[k].to_numpy(), idx) for k in cols},
        }
    return out


def components(e):
    """Descriptive moment estimates; incompatible signs stay visible."""
    out = {}
    for c in CONDITIONS:
        person = []
        for _, sub in e.groupby("subject"):
            groups = []
            for _, g in sub.groupby(["action", "event"]):
                x, y = g[c + "_peak_pp"], g.kinect_peak_pp
                cov = np.cov(x, y, ddof=1)
                groups.append((cov[0, 0], cov[1, 1], cov[0, 1]))
            person.append(np.mean(groups, axis=0))
        vx, vy, shared = np.array(person).T
        idx = np.random.default_rng(705).integers(
            0, len(person), size=(BOOT, len(person))
        )
        out[c] = {
            k: interval(x, idx)
            for k, x in {
                "flow_var": vx,
                "kinect_var": vy,
                "covariance": shared,
                "flow_minus_cov": vx - shared,
                "kinect_minus_cov": vy - shared,
                "difference_var": vx + vy - 2 * shared,
            }.items()
        }
    return out


def evaluate(cache, out):
    t, e = controls(*load(cache))
    out.mkdir(exist_ok=True, parents=True)
    if (
        len(t) != 95
        or len(e) != 126
        or t.isnull().any().any()
        or e.isnull().any().any()
    ):
        raise ValueError("Incomplete cohort")
    t.to_csv(out / "trials.csv", index=False, float_format="%.8f")
    e.to_csv(out / "events.csv", index=False, float_format="%.8f")
    result = {
        "video_pairs_per_condition": int((t.rgb_frames - 1).sum()),
        "camera": {k: int(t[k].sum()) for k in t if k.endswith(("_failed", "_fitted"))},
        "directional_events": len(e),
        "participant_means": summarize(t),
        "within_person_task_event_pp2": components(e),
    }
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result["participant_means"]["all"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evaluate(args.cache, args.output)
