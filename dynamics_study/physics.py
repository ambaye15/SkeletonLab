"""Generate motion clusters once. The same trajectories are reused for all camera interventions."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, argparse
from robust.bank import simulate
from skeleton.simulate import sample
import numpy as np, pandas as pd

TASKS = ["flap", "rock", "both"]


def plan(i):
    task = TASKS[i % 3]
    styles = {
        "flap": [
            "bio_exchange",
            "bio_settle",
            "bio_free",
            "bio_balance",
            "bio_distal",
            "bio_folded",
        ],
        "rock": [
            "bio_exchange",
            "bio_settle",
            "bio_free",
            "bio_guarded",
            "bio_folded",
            "bio_open",
        ],
        "both": ["bio_exchange", "bio_settle", "bio_linked", "bio_separate"],
    }
    seed = 5000 + i
    # Each task has its own seed. Styles recur across partitions, and body and controller draws are independent.
    j = i // 3
    split = "train" if j < 44 else "validation" if j < 56 else "test"
    return task, styles[task][j % len(styles[task])], seed, split


def worker(job):
    i, root = job
    f = root / f"{i:03d}.npz"
    if f.exists():
        return json.loads(str(np.load(f)["meta"]))
    task, style, k, split = plan(i)
    c, r, x, s = simulate(task, style, k)
    s.update(id=i, split=split, breadth=c.breadth, arms=c.arms)
    rig = {}
    if s["passed"]:
        rig = sample(r, x, 12)
        flex = np.stack(
            [x["q"][:, r.names.index("wrist_" + j + ".flexion")] for j in ("l", "r")], 1
        )
        lag = np.maximum(0, np.rint(500 * rig["times"]).astype(int) - 25)
        curl = (
            0.24
            + 0.22 * np.tanh(flex[lag] * 1.7)
            + 0.05 * np.cos(3 * rig["times"][:, None])
        )
        rig.update(
            curl=curl,
            detail=True,
            pitch=x["q"][:, r.names.index("spine.pitch")],
            wrist=flex,
        )
    with f.with_suffix(".part").open("wb") as file:
        np.savez_compressed(file, meta=json.dumps(s), **rig)
    f.with_suffix(".part").replace(f)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(worker, [(i, a.cache) for i in range(240)])):
            rows.append(row)
            if i % 12 == 11:
                print(len(rows), sum(r["passed"] for r in rows), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv("study_v2/physical.csv", index=False)
    print(d.groupby(["task", "split"]).passed.agg(["sum", "size"]))
