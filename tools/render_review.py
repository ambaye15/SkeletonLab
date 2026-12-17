"""Rerender three confirmation trajectories with Blender. Run from the project root."""

import os, subprocess, sys, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from dynamics_study.physics import plan
from robust.bank import simulate
from skeleton.simulate import sample

JOBS = [(252, -19, 0), (247, 48, 2), (254, 24, 1)]


def render_one(job):
    root, case, width, samples, threads = job
    i, yaw, clothes = case
    folder = root / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    task, style, seed, _ = plan(i)
    config, robot, x, audit = simulate(task, style, seed)
    if not audit["passed"]:
        raise ValueError(audit)
    rig = sample(robot, x, 24)
    flex = np.stack(
        [x["q"][:, robot.names.index("wrist_" + j + ".flexion")] for j in ("l", "r")], 1
    )
    lag = np.maximum(0, np.rint(500 * rig["times"]).astype(int) - 25)
    curl = (
        0.24
        + 0.22 * np.tanh(flex[lag] * 1.7)
        + 0.05 * np.cos(3 * rig["times"][:, None])
    )
    rig.update(curl=curl, detail=True)
    np.savez_compressed(folder / "rig.npz", **rig)
    log = folder / "render.log"
    with log.open("w") as f:
        subprocess.run(
            [
                "blender",
                "-b",
                "-t",
                str(threads),
                "--python-exit-code",
                "1",
                "-P",
                "skeleton/stage.py",
                "--",
                str(folder / "rig.npz"),
                str(folder / "frames"),
                "0",
                str(len(curl)),
                str(width),
                str(samples),
                str(yaw),
                str(threads),
            ],
            env={**os.environ, "WARDROBE": str(clothes)},
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(i, "rendered", flush=True)
    from skeleton.render import process

    process(folder / "frames", folder)
    print(i, "encoded", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--samples", type=int, default=4)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        list(
            pool.map(
                render_one, [(a.output, j, a.width, a.samples, a.threads) for j in JOBS]
            )
        )
