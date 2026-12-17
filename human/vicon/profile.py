"""Learn pooled spline shape, peak excursion and duration for UI-PRMD m07."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist, pdist

PHASE = np.linspace(0, 1, 31)
KNOT = np.linspace(0, 1, 11)
BASIS = CubicSpline(KNOT, np.eye(len(KNOT))[:, 1:-1], bc_type="clamped")(PHASE)
DEFAULT = Path(__file__).with_name("prior.json")


def load(path=DEFAULT):
    return json.loads(Path(path).read_text())


def segmented(path):
    """Read correct segmented Vicon marker files in memory, without writing traces."""
    rows, distances = [], []
    with ZipFile(path) as archive:
        lookup = {
            Path(name).name: name
            for name in archive.namelist()
            if "Vicon" in name.split("/") and name.endswith("_positions.txt")
        }
        for person in range(1, 11):
            for trial in range(1, 11):
                key = f"m07_s{person:02d}_e{trial:02d}_positions.txt"
                if key not in lookup:
                    raise ValueError(
                        "Expected the correct UI-PRMD segmented archive with all m07 Vicon position files"
                    )
                with archive.open(lookup[key]) as f:
                    v = np.loadtxt(f, delimiter=",").reshape(-1, 39, 3)
                if (np.linalg.norm(v[:, [9, 13, 14, 16, 20, 21]], axis=-1) < 10).any():
                    continue
                x = np.stack(
                    [v[:, j + 4 : j + 6].mean(1) - v[:, j] for j in (9, 16)], axis=1
                )
                y = np.array(
                    [
                        np.interp(PHASE, np.linspace(0, 1, len(x)), dim)
                        for dim in x.reshape(len(x), -1).T
                    ]
                ).T.reshape(31, 2, 3)
                norm = np.linalg.norm(y, axis=-1, keepdims=True)
                if norm.min() < 1.0e-8 or not np.isfinite(y).all():
                    raise ValueError("Arm trajectory incomplete")
                unit = y / norm
                distances.append([pdist(unit[:, j])[:30] for j in range(2)])
                rows.append([person, 7, 0, trial, len(v), 0, 0])
    return np.array(rows), np.array(distances)


def read(path):
    if Path(path).suffix.lower() == ".zip":
        meta, chord = segmented(path)
    else:
        with np.load(path, allow_pickle=False) as z:
            meta = z["meta"]
            keep = (meta[:, 1] == 7) & (meta[:, 2] == 0) & (meta[:, 6] == 0)
            # System 0 is Vicon. First 30 condensed distances are pairs (0,t).
            chord = z["paths"][keep, 0, :, :30]
            meta = meta[keep]
    if not len(meta):
        raise ValueError("No complete Vicon m07 recordings")
    if (
        chord.shape[1:] != (2, 30)
        or not np.isfinite(chord).all()
        or chord.min() < 0
        or chord.max() > 2.00001
    ):
        raise ValueError("Expected distances on the unit sphere")
    both = np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))
    angle = np.c_[
        np.zeros(len(meta)), both[np.arange(len(meta)), both.max(2).argmax(1)]
    ]
    peak = angle.max(1)
    if (peak < 1).any() or (meta[:, 4] < 2).any():
        raise ValueError("Invalid excursion or sample count")
    return meta[:, 0], (meta[:, 4] - 1) / 100.0, peak, angle / peak[:, None]


def fit(seconds, peak, shape):
    knots = np.linalg.lstsq(BASIS, shape.T, rcond=None)[0].T
    feat = np.c_[np.log(seconds), np.log(peak), knots]
    return {"mean": feat.mean(0).tolist(), "cov": np.cov(feat.T).tolist()}


def reconstruct(features):
    profiles = np.maximum(features[:, 2:] @ BASIS.T, 0.0)
    return profiles / np.maximum(1e-8, profiles.max(1, keepdims=True))


def generate(model, seed, n):
    z = np.random.default_rng(seed).multivariate_normal(model["mean"], model["cov"], n)
    return np.exp(z[:, 0]), np.exp(z[:, 1]), reconstruct(z)


def draw(seed=0, model=None):
    duration, peak, shape = generate(load() if model is None else model, seed, 1)
    return {
        "seed": seed,
        "sampled_duration_s": float(duration[0]),
        "sampled_excursion_deg": float(peak[0]),
        "motion_s": round(float(np.clip(duration[0], 1.75, 4.0)) * 500) / 500,
        "target_sweep_deg": float(np.clip(0.66 * peak[0], 60, 115)),
        "normalized_profile": shape[0].tolist(),
    }


def evaluate(pid, seconds, peak, shape):
    report = []
    for j, p in enumerate(np.unique(pid)):
        train = pid != p
        test = ~train
        model = fit(seconds[train], peak[train], shape[train])
        u = np.minimum(PHASE, 1 - PHASE) * 2
        sine = np.sin(np.pi * PHASE) ** 2
        jerk = u**3 * (10 - 15 * u + 6 * u**2)
        mean = reconstruct(np.array([model["mean"]]))[0]
        d, a, x = generate(model, j + 103, 512)

        # Euclidean energy score scaled by sqrt(31), lower is better.
        def score(draws, test=test):
            return float(
                (cdist(draws, shape[test]).mean() - 0.5 * cdist(draws, draws).mean())
                / np.sqrt(31)
            )

        stats = {}
        for label, profile in [("sine", sine), ("min_jerk", jerk), ("learned", mean)]:
            stats[label + "_rmse"] = float(
                np.sqrt(np.mean((shape[test] - profile) ** 2, axis=1)).mean()
            )
            stats[label + "_speed_rmse"] = float(
                np.sqrt(
                    np.mean((np.diff(shape[test] - profile) * 30) ** 2, axis=1)
                ).mean()
            )
            stats[label + "_energy"] = score(profile[None])
        stats["sampled_energy"] = score(x)
        stats["empirical_energy"] = score(shape[train])
        stats["empirical_mean_rmse"] = float(
            np.sqrt(np.mean((shape[test] - shape[train].mean(0)) ** 2, axis=1)).mean()
        )
        stats["duration_mae_s"] = float(np.mean(abs(np.median(d) - seconds[test])))
        stats["peak_mae_deg"] = float(np.mean(abs(np.median(a) - peak[test])))
        report.append(stats)
    return {
        "trials": len(pid),
        "participants": len(report),
        "mean_scores": {k: float(np.mean([r[k] for r in report])) for k in report[0]},
        "wins_energy_vs_empirical": sum(
            r["sampled_energy"] < r["empirical_energy"] for r in report
        ),
        "wins_rmse_vs_sine": sum(r["learned_rmse"] < r["sine_rmse"] for r in report),
        "wins_energy_vs_sine": sum(
            r["sampled_energy"] < r["sine_energy"] for r in report
        ),
        "wins_rmse_vs_min_jerk": sum(
            r["learned_rmse"] < r["min_jerk_rmse"] for r in report
        ),
        "wins_energy_vs_min_jerk": sum(
            r["sampled_energy"] < r["min_jerk_energy"] for r in report
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = read(args.npz)
    prior = fit(*data[1:])
    results = evaluate(*data)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, obj in [("prior", prior), ("validation", results)]:
        (args.out / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(results, indent=2))
