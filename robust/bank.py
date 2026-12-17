"""Paired physical trials. Each cache entry represents one simulation across all cameras."""

import numpy as np, json, argparse, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from skeleton.simulate import Robot, examine, mj
from noise.bank import settings, observed
from scipy.ndimage import gaussian_filter1d

TASKS = ("flap", "rock")
MODES = ("studio", "bio_folded", "bio_distal", "bio_open")


def config(task, style, seed):
    c, draw = settings(task if task != "both" else "rock", seed)
    if task == "both":
        c = replace(
            c, movement="both", amplitude=min(c.amplitude, 11.0), rate=min(0.88, c.rate)
        )
    if style.startswith("bio_"):
        c = replace(c, fps=60)
    return c, draw


def audit(r, x):
    s = examine(r, x)
    if not s["completed"]:
        return dict(**s, passed=False)
    err = np.rad2deg(x["q"][:, r.upper] - x["ref"][:, 10 + r.upper])
    a = x["q"][:, 6:]
    bounds = r.m.jnt_range[6:]
    v = x["v"][:, r.upper]
    s.update(
        max_rms=float(np.sqrt((err**2).mean(0)).max()),
        peak_error=float(abs(err).max()),
        limit_excess=float(
            np.rad2deg(np.maximum(a - bounds[:, 1], bounds[:, 0] - a)).clip(0).max()
        ),
        control_saturation=float((x["ctrl"] > 0.995).mean()),
        peak_speed=float(abs(v).max()),
        jerk_rms=float(
            np.sqrt(
                np.square(
                    np.gradient(
                        np.gradient(gaussian_filter1d(v, 10, axis=0), 0.002, axis=0),
                        0.002,
                        axis=0,
                    )[30:-30]
                ).mean()
            )
        ),
        work_abs=float(np.sum(np.abs(x["tau"] * x["v"])) * 0.002),
    )
    # Probe all dynamic contacts at 50 Hz. Negative signed distance means overlap.
    d = mj.MjData(r.m)
    deep = 0
    hits = 0
    for a in x["q"][::10]:
        d.qpos[:] = a
        mj.mj_forward(r.m, d)
        ds = [
            contact.dist
            for contact in d.contact
            if np.all(r.m.geom_bodyid[contact.geom] != 0)
        ]
        if ds:
            deep = max(deep, -min(ds))
            hits += 1
    s.update(
        sampled_self_mm=1000 * float(deep),
        self_frames=hits,
        checked_frames=len(x["q"][::10]),
    )
    s["passed"] = bool(
        s["support"] >= 0.99
        and s["max_rms"] < 5
        and s["limit_excess"] < 2
        and s["slip_p95_cm_s"] is not None
        and s["slip_p95_cm_s"] < 2
        and deep < 0.01
    )
    return s


def simulate(task, style, k):
    c, draw = config(task, style, k)
    r = Robot(c, "muscle", adaptive=True, style=style, draw=draw)
    x = r.run()
    s = audit(r, x)
    s.update(task=task, style=style, seed=k, rate=c.rate, amplitude=c.amplitude)
    return c, r, x, s


def trial(item):
    task, mode, seed, root = item
    f = root / f"{task}_{mode}_{seed:03d}.npz"
    if f.exists():
        return
    c, r, x, s = simulate(task, mode, seed)
    extra = observed(r.m, x) if s["completed"] else {}
    with f.with_suffix(".part").open("wb") as file:
        np.savez_compressed(file, meta=json.dumps(s), **extra)
    os.replace(f.with_suffix(".part"), f)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--stop", type=int, default=24)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [
        (t, m, k, args.out)
        for k in range(args.start, args.stop)
        for t in TASKS
        for m in MODES
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(trial, jobs)):
            if (i + 1) % 8 == 0:
                print(i + 1, len(jobs), flush=True)


if __name__ == "__main__":
    main()
