"""Fixed simulation factorial. Each seed is a cluster; all views share its movement."""

import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse, json
from skeleton.simulate import Robot, preset, examine, mj
from .driver import OPTIONS


def settings(label, seed):
    rand = np.random.default_rng(81000 + seed)
    flap = label == "flap"
    rate = rand.uniform(0.95, 1.78) if flap else rand.uniform(0.56, 1.04)
    amp = rand.uniform(12, 23) if flap else rand.uniform(7, 14)
    case = replace(
        preset(label),
        seed=701 + seed,
        amplitude=float(amp),
        rate=float(rate),
        arms=float(rand.uniform(0.92, 1.06)),
        breadth=float(rand.uniform(0.94, 1.06)),
        width=184,
        height=164,
    )
    return case, 1991 + seed


def observed(m, x, idx=None):
    d = mj.MjData(m)
    if idx is None:
        idx = np.arange(400, 2100, 100)  # 0.8 to 4.0 s inclusive at 5 Hz
    points = []
    pos = []
    rot = []
    for i in idx:
        d.qpos[:] = x["q"][i]
        mj.mj_forward(m, d)
        points.append(d.site_xpos.copy())
        pos.append(d.geom_xpos.copy())
        rot.append(d.geom_xmat.reshape(-1, 3, 3).copy())
    return dict(
        t=x["time"][idx],
        joint_positions=points,
        part_pos=pos,
        part_rot=rot,
        joint_names=[m.site(i).name for i in range(m.nsite)],
        part_names=[m.geom(i).name for i in range(m.ngeom)],
        person=m.geom_bodyid != 0,
        box=m.geom_type == mj.mjtGeom.mjGEOM_BOX,
        size=m.geom_size.copy(),
        color=m.geom_rgba[:, :3].copy(),
    )


def trial(item):
    label, seed, style, tmp = item
    p = tmp / f"{label}-{seed}-{style}.npz"
    c, draw = settings(label, seed)
    if p.exists():
        return
    r = Robot(c, "muscle", adaptive=True, style=style, draw=draw)
    x = r.run()
    s = examine(r, x)
    valid = s["completed"] and s["support"] >= 0.99 and s["rms_deg"] <= 5
    s.update(label=label, seed=seed, style=style, accepted=valid)
    np.savez_compressed(p, meta=json.dumps(s), **(observed(r.m, x) if valid else {}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tmp", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.tmp.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        args = [
            (label, k, style, a.tmp)
            for k in range(18)
            for label in ("flap", "rock")
            for style in OPTIONS
        ]
        for i, _ in enumerate(pool.map(trial, args)):
            if i % 18 == 17:
                print(i + 1, "of", len(args), flush=True)
