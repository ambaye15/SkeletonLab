"""Fit aggregate timing statistics and test against unseen participants."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import ndtri

from .model import HIGH, LOW, RATE, TASKS, OnlineSession, decode, encode, schedule

COLUMNS = [
    "participant_id",
    "video_id",
    "behavior",
    "start_sec",
    "end_sec",
    "duration_sec",
    "topo_mask_period_reliable",
    "topo_mask_frequency_hz",
]
PROBS = (np.arange(199) + 0.5) / 199
ZQ = ndtri(PROBS)


def read(path):
    d = pd.read_csv(
        path, usecols=COLUMNS, dtype={"participant_id": str, "video_id": str}
    )
    d = d.rename(
        columns={
            "participant_id": "pid",
            "video_id": "vid",
            "behavior": "task",
            "duration_sec": "duration",
        }
    )
    d.task = d.task.replace("flap_rock", "both")
    if d.empty or not d.task.isin(TASKS).all() or d[["pid", "vid"]].isna().any().any():
        raise ValueError("Missing keys or unsupported behaviors")
    if (
        not np.isfinite(d[["duration", "start_sec", "end_sec"]]).all().all()
        or (d.duration <= 0).any()
    ):
        raise ValueError("Nonfinite clock or nonpositive duration")
    if not np.allclose(d.duration, d.end_sec - d.start_sec, rtol=0, atol=0.001):
        raise ValueError("Duration inconsistent with event clock")
    d = d.sort_values(["pid", "vid", "start_sec"]).reset_index(drop=True)
    by = d.groupby(["pid", "vid"])
    d["i"] = by.cumcount()
    d["prev"] = by.task.shift()
    d["gap"] = d.start_sec - by.end_sec.shift()
    if (d.gap < -1e-6).any():
        raise ValueError("Overlapping events. Resolve label overlaps before fitting")
    d["gap"] = d.gap.clip(lower=0.0)
    d["gap_key"] = np.where(d.task.eq(d.prev), "gap_same", "gap_switch")
    ok = d.topo_mask_period_reliable.astype(str).str.lower().isin(["true", "1", "1.0"])
    d["flagged"] = ok & d.task.eq("rock")
    f = d.topo_mask_frequency_hz
    d["rate"] = f.where(d.flagged & f.gt(LOW) & f.lt(HIGH))
    return d


def channel(d, k):
    if k == RATE:
        return d.dropna(subset="rate").assign(y=lambda x: x.rate)
    if k.startswith("gap"):
        return d[d.gap_key.eq(k)].dropna(subset="gap").assign(y=lambda x: x.gap)
    return d[d.task.eq(k)].assign(y=lambda x: x.duration)


def weights(d):
    n = d.groupby("pid").pid.transform("size").to_numpy()
    # Give a person's total contribution a soft ceiling. Very sparse cells
    # (e.g., a single occurrence of one label) do not dominate the estimates.
    w = 1 / (n + 12.0)
    return w / w.sum()


def categorical(d):
    counts = pd.crosstab(d.pid, d.task).reindex(columns=TASKS, fill_value=0).to_numpy()
    if not counts.size:
        raise ValueError("No data for at least one transition row")
    n = counts.sum(axis=1)
    f = counts / n[:, None]
    w = n / (n + 12.0)
    m = np.average(f, axis=0, weights=w)
    # Match Dirichlet-multinomial overdispersion after subtracting finite
    # multinomial sampling variation from the squared deviations.
    total_var = max(1 - m @ m, 1e-7)
    s2 = np.average(((f - m) ** 2).sum(axis=1), weights=w)
    inv_n = np.average(1 / n, weights=w)
    icc = np.clip((s2 / total_var - inv_n) / max(1 - inv_n, 1e-6), 1 / 80, 0.5)
    m = (m + 0.01) / 1.03
    return m, m * (1 / icc - 1)


def moments(d, key):
    if d.pid.nunique() < 2:
        raise ValueError(f"Need at least two training people for {key}")
    z = encode(key, d.y.to_numpy())
    w = weights(d)
    mean = float(w @ z)
    var = max(float(w @ ((z - mean) ** 2)), 1e-6)
    # Half squared increments cancel each person's intercept. Match the
    # within-person variogram over lag bins and across recording boundaries.
    # Independent event noise + stationary drift with fixed 0.85 persistence.
    rho = 0.85
    X, Y = [], []
    for _, row in d.assign(z=z).groupby("pid"):
        if len(row) < 2:
            continue
        i, j = np.triu_indices(len(row), 1)
        v, t, y = row.vid.to_numpy(), row.i.to_numpy(), row.z.to_numpy()
        same = v[i] == v[j]
        lag = np.where(same, t[j] - t[i], 1000)
        inc = 0.5 * (y[i] - y[j]) ** 2
        for lo, hi in [(1, 1), (2, 3), (4, 7), (8, 15), (16, 999), (1000, 1000)]:
            used = (lag >= lo) & (lag <= hi)
            if used.any():
                n = min(len(row), int(used.sum()))
                a = (n / (n + 12.0)) ** 0.5
                X.append([a, a * (1 - np.mean(rho ** lag[used]))])
                Y.append(a * inc[used].mean())
    if not X:
        raise ValueError("Insufficient repeated events")
    white, drift = nnls(X, Y)[0]
    white = max(white, 0.05 * var)
    scale = min(1.0, var / (white + drift))
    return {
        "mean": mean,
        "white": float(white * scale),
        "drift": float(drift * scale),
        "person": float(max(0.0, var - (white + drift) * scale)),
        "rho": rho,
    }


def fit(d):
    alpha = {k: categorical(d[d.prev.eq(k)])[1].tolist() for k in TASKS}
    start = categorical(d[d.i.eq(0)])[0]
    keys = (*TASKS, "gap_same", "gap_switch", RATE)
    return {
        "schema": 1,
        "tasks": list(TASKS),
        "initial": start.tolist(),
        "alpha": alpha,
        "channels": {k: moments(channel(d, k), k) for k in keys},
    }


def empirical(d):
    w, x = weights(d), d.y.to_numpy()
    order = np.argsort(x)
    cum = np.cumsum(w[order])
    return x[order][np.searchsorted(cum, PROBS)]


def crps(q, y):
    """Midpoint quadrature of twice the quantile loss in original units."""
    return float(2 * np.mean(np.maximum(PROBS * (y - q), (PROBS - 1) * (y - q))))


def empirical_update(q, past):
    """Simple online competitor. Give the pooled quantiles four pseudo-events."""
    if not past:
        return q
    obs = np.r_[q, past]
    weights = np.r_[np.full(len(q), 4 / len(q)), np.ones(len(past))]
    order = np.argsort(obs)
    cum = np.cumsum(weights[order])
    return obs[order][np.searchsorted(cum, PROBS * cum[-1])]


def assess(train, test):
    model = fit(train)
    par = model["channels"]
    # Isolate the contribution of local drift. Setting rho to zero keeps
    # both marginal uncertainty and the shared random intercept unchanged.
    static_model = {**model, "channels": {k: {**p, "rho": 0.0} for k, p in par.items()}}
    q_emp = {k: empirical(channel(train, k)) for k in par}
    iid = categorical(train)[0]
    scores = []
    for _, rec in test.groupby(["pid", "vid"]):
        state = OnlineSession(model)
        static = OnlineSession(static_model)
        past = {k: [] for k in par}
        for row in rec.itertuples():
            obs = [("duration_s", row.task, row.duration)]
            if row.i > 0:
                truth = np.eye(3)[TASKS.index(row.task)]
                a = state.probabilities()
                b = np.array(model["alpha"][row.prev])
                history = state.alpha[row.prev] - b
                laplace = (history + 1) / (history.sum() + 3)
                scores.append(
                    {
                        "target": "next_task",
                        "laplace": ((laplace - truth) ** 2).sum(),
                        "iid": ((iid - truth) ** 2).sum(),
                        "pooled": ((b / b.sum() - truth) ** 2).sum(),
                        "adaptive": ((a - truth) ** 2).sum(),
                    }
                )
                obs.append(("gap_s", row.gap_key, row.gap))
            if np.isfinite(row.rate):
                obs.append((RATE, RATE, row.rate))
            for target, k, x in obs:
                p = par[k]
                z0 = p["mean"] + (p["white"] + p["drift"] + p["person"]) ** 0.5 * ZQ
                q = state.quantiles(k, PROBS)
                lo, hi = state.quantiles(k, [0.05, 0.95])
                # Scores are computed before assimilating this observation.
                result = {
                    "target": target,
                    "empirical": crps(q_emp[k], x),
                    "online_empirical": crps(empirical_update(q_emp[k], past[k]), x),
                    "intercept_only": crps(static.quantiles(k, PROBS), x),
                    "pooled": crps(decode(k, z0), x),
                    "adaptive": crps(q, x),
                    "covered90": float(lo <= x <= hi),
                }
                if target == "duration_s":
                    result["fixed"] = abs(x - 5.0)
                elif k == RATE:
                    result["uniform"] = crps(LOW + (HIGH - LOW) * PROBS, x)
                scores.append(result)
                past[k].append(x)
            for learner in (state, static):
                learner.observe(
                    row.task,
                    row.duration,
                    row.gap if row.i else None,
                    row.rate if np.isfinite(row.rate) else None,
                )
    return pd.DataFrame(scores)


def validate(d):
    folds = []
    for i, (pid, test) in enumerate(d.groupby("pid")):
        train = d[~d.pid.eq(pid)]
        folds.append(assess(train, test).assign(fold=i))
    results = {}
    for k, rows in pd.concat(folds).groupby("target"):
        avg = rows.groupby("fold").mean(numeric_only=True).dropna(axis=1, how="all")
        difference = avg.adaptive - avg.pooled
        rival = avg.laplace if k == "next_task" else avg.online_empirical
        results[k] = {
            "events": len(rows),
            "people": len(avg),
            "means": avg.mean().to_dict(),
            "wins_over_online_baseline": int((avg.adaptive < rival).sum()),
            "wins_over_pooled": int((difference < 0).sum()),
            "delta_min": float(difference.min()),
            "delta_max": float(difference.max()),
        }
    return results


def summary(task, duration, gap, prev):
    known = np.isfinite(gap)
    return {
        "repeat_probability": float(np.mean(task[known] == prev[known])),
        "duration_median": float(np.median(duration)),
        "duration_over_20": float(np.mean(duration > 20)),
        "duration_under_2.5": float(np.mean(duration < 2.5)),
        "gap_median": float(np.median(gap[known])),
        "gap_over_60": float(np.mean(gap[known] > 60)),
    }


def rollout(d, draws=32):
    """Use the recording length (count only) of each unseen recording."""
    stats = []

    def add(i, source, recordings):
        person = [np.concatenate(arr) for arr in zip(*recordings)]
        stats.append(dict(pid=i, source=source, unit="person", **summary(*person)))
        for rec in recordings:
            if len(rec[0]) > 1:
                stats.append(
                    dict(pid=i, source=source, unit="recording", **summary(*rec))
                )

    for i, (pid, test) in enumerate(d.groupby("pid")):
        model = fit(d[~d.pid.eq(pid)])
        observed = [
            (
                r.task.to_numpy(),
                r.duration.to_numpy(),
                r.gap.to_numpy(),
                r.prev.to_numpy(),
            )
            for _, r in test.groupby("vid")
        ]
        add(i, "observed", observed)
        for s in range(draws):
            sims = []
            for j, r in enumerate(observed):
                a = schedule(len(r[0]), seed=[9267, i, j, s], model=model)
                t = np.array([e["task"] for e in a])
                g = np.array([e["gap_before_s"] for e in a], dtype=float)
                sims.append(
                    (t, np.array([e["duration_s"] for e in a]), g, np.roll(t, 1))
                )
            add(i, "generated", sims)
    frame = pd.DataFrame(stats)
    result = {}
    for unit, r in frame.groupby("unit"):
        result[unit] = (
            r.drop(columns="unit")
            .groupby(["pid", "source"])
            .mean()
            .groupby("source")
            .mean()
            .to_dict("index")
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    d = read(args.csv)
    model = fit(d)
    counts = {
        "people": d.pid.nunique(),
        "videos": d.groupby(["pid", "vid"]).ngroups,
        "events": len(d),
        "task": d.task.value_counts().to_dict(),
        "gaps": int(d.gap.count()),
        "flagged_rock": int(d.flagged.sum()),
        "supported_rock": int(d.rate.count()),
    }
    results = {"counts": counts, "predictive": validate(d), "free_runs": rollout(d)}
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in [("prior", model), ("validation", results)]:
        (args.out / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
