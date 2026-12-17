"""Track a scalar waveform derived from a complete observed 2 s pose segment.
No participant-specific series are saved by the study."""

from pathlib import Path
import numpy as np, pandas as pd
from io import BytesIO
from zipfile import ZipFile
from dataclasses import replace
from scipy.interpolate import PchipInterpolator
from .targets import target, PRIMARY
from .motion import run_motion, DOF_IDS
from .examples import preset
from concurrent.futures import ProcessPoolExecutor


def waveform(x, task):
    shoulders = x[:, :2]
    obs = (
        shoulders.mean(1)
        if task == "rock"
        else (x[:, 2:] - shoulders).reshape(len(x), -1)
    )
    obs = obs - obs.mean(0)
    u, s, v = np.linalg.svd(obs, full_matrices=False)
    if s[0] < 1e-5:
        raise ValueError("No variation in observed pose")
    y = u[:, 0] * np.sign(v[0, np.argmax(np.abs(v[0]))])
    return y / np.max(abs(y)), s[0] ** 2 / (s @ s)


def reference(c, time, values):
    """Time and values must span exactly two seconds. Use one second of margin at either end."""
    if c.movement not in ["flap", "rock"] or c.seconds != 4:
        raise ValueError("Use a four-second rock or flap case")
    if (
        time[0] != 0
        or time[-1] != 2
        or not np.all(np.diff(time) > 0)
        or not np.isfinite(values).all()
        or abs(values).max() > 1.000001
    ):
        raise ValueError(
            "Expected increasing 0..2 s timestamps and a finite drive in [-1,1]"
        )
    t, q = target(c, DOF_IDS, 0.485 if c.movement == "rock" else 0.745)
    drive = PchipInterpolator(time, values)
    h = np.clip(np.minimum(t, c.seconds - t), 0, 1)
    g = 0.5 - 0.5 * np.cos(np.pi * h)

    def shape(lag=0):
        return c.amplitude * g * drive(np.clip(t - 1 - lag, 0, 2))

    def put(n, x):
        q[:, DOF_IDS.index(n)] = np.deg2rad(x)

    if c.movement == "rock":
        put("spine.pitch", 9 + shape())
        put("neck.pitch", 3 - 0.35 * shape(0.045))
    for side in ["l", "r"]:
        if c.movement == "flap":
            put("shoulder_" + side + ".abduction", 39 + shape())
            put("shoulder_" + side + ".flexion", 14 + 0.37 * shape())
            put("elbow_" + side + ".flexion", 60 + 0.76 * shape(0.04))
            put("wrist_" + side + ".flexion", 0.92 * shape(0.075))
        else:
            put("shoulder_" + side + ".flexion", 23 - 0.45 * shape(0.045))
            put("elbow_" + side + ".flexion", 65 + 0.32 * shape(0.065))
    return q


def sine(t, y):
    def fit(f):
        a = 2 * np.pi * f * t
        B = np.c_[np.sin(a), np.cos(a), np.ones(len(t))]
        z = B @ np.linalg.lstsq(B, y, rcond=None)[0]
        return np.mean((y - z) ** 2), z

    return min(
        (fit(f) for f in np.arange(0.25, min(2.4, 0.48 / np.median(np.diff(t))), 0.01)),
        key=lambda q: q[0],
    )[1].clip(-1, 1)


def trial(item):
    task, pid, ts, y, frac = item
    c = replace(preset(task), seconds=4, fps=20, amplitude=10 if task == "rock" else 16)
    i = DOF_IDS.index(PRIMARY[task])
    row = dict(task=task, pid=pid, explained=frac)
    for label, wave in [("observed", y), ("sine", sine(ts, y))]:
        q = reference(c, ts, wave)
        m = run_motion(c, q)
        measured = (
            np.interp(ts + 1, m["t"], np.rad2deg(m["q"][:, i]))
            - (9 if task == "rock" else 39)
        ) / c.amplitude
        row[label] = np.sqrt(np.mean((measured - y) ** 2))
        row[label + "_deg"] = np.sqrt(np.mean(np.rad2deg(m["q"][:, i] - q[:, i]) ** 2))
    row["win"] = int(row["observed"] < row["sine"])
    return row


def select(root):
    df = pd.read_csv(root / "prism_pose_merged(4).csv")
    df = df[df.duration_sec.between(3, 5) & df.behavior.isin(["rock", "flap"])]
    segments = []
    with ZipFile(root / "pose_tracks.zip") as z:
        for (task, pid), group in df.groupby(["behavior", "participant_id"]):
            observed = []
            for r in group.sort_values(["video_id", "start_frame"]).itertuples():
                lo = int(r.core_start_frame - r.analysis_start_frame)
                hi = int(r.core_end_frame - r.analysis_start_frame)
                ids = [5, 6, 9, 10]
                with np.load(
                    BytesIO(z.read("pose_tracks/" + r.episode_id + ".npz")),
                    allow_pickle=False,
                ) as d:
                    x = d["xy"][lo:hi, ids].astype(float)
                    conf = d["confidence"][lo:hi, ids]
                ok = (conf >= 0.5).all(1) & np.isfinite(x).all((1, 2))
                n = int(np.ceil(2 * r.fps)) + 1
                if n > len(ok):
                    continue
                ix = np.flatnonzero(np.convolve(ok, np.ones(n), "valid") == n)
                if not len(ix):
                    continue
                x = x[ix[0] : ix[0] + n]
                ts = np.arange(n) / r.fps
                x[-1] = x[-2] + (x[-1] - x[-2]) * (2 - ts[-2]) * r.fps
                ts[-1] = 2
                try:
                    y, frac = waveform(x, task)
                except ValueError:
                    continue
                observed.append((task, pid, ts, y, frac))
            if observed:
                segments += [
                    observed[i]
                    for i in np.linspace(
                        0, len(observed) - 1, min(5, len(observed)), dtype=int
                    )
                ]
    return segments


def study(root, workers=3):
    with ProcessPoolExecutor(workers) as pool:
        rows = pd.DataFrame(pool.map(trial, select(root)))
    by_person = rows.groupby(["task", "pid"]).mean(numeric_only=True)
    result = by_person.groupby(level=0).mean()
    result["people"] = by_person.groupby(level=0).size()
    result["clips"] = rows.groupby("task").size()
    result["clip_wins"] = rows.groupby("task").win.sum()
    result.to_csv("results/imitation.csv")
    print(result.to_string())


if __name__ == "__main__":
    import sys

    study(Path(sys.argv[1]))
