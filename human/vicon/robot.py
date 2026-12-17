"""Apply a synthetic abduction command to the standing muscle rig."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .profile import PHASE, draw

PAD = 0.45


def command(motion, pose_time):
    active = CubicSpline(PHASE, motion["normalized_profile"], bc_type="clamped")
    u = np.clip((pose_time - PAD) / motion["motion_s"], 0, 1)
    return 14 + motion["target_sweep_deg"] * np.clip(active(u), 0.0, 1.0)


def simulate(seed=0, folder=None, model=None, include_profile=False):
    from robust.bank import audit
    from skeleton.simulate import Robot, mj, preset, sample

    motion = draw(seed, model)
    c = replace(preset("flap"), seconds=motion["motion_s"] + 2 * PAD, seed=seed, fps=60)
    # The standing rig supplies ground contacts and the COM reference. Replace
    # every upper-body target before integration. No state changes during run.
    r = Robot(c, "muscle", adaptive=True, style="bio_balance", draw=seed)
    t = r.f.x
    p = r.f(t)
    p[:, 10 + r.upper] = 0
    for joint, angle in {
        "spine.pitch": 2,
        "neck.pitch": 2,
        "shoulder_l.abduction": 14,
        "shoulder_r.abduction": command(motion, t),
        "shoulder_l.flexion": 6,
        "shoulder_r.flexion": 6,
        "elbow_l.flexion": 14,
        "elbow_r.flexion": 14,
    }.items():
        p[:, 10 + r.names.index(joint)] = np.deg2rad(angle)
    r.f = CubicSpline(t, p)
    r.d.qpos[r.upper] = r.f(0)[10 + r.upper]
    r.rest = r.d.qpos.copy()
    mj.mj_forward(r.m, r.d)
    out = r.run()
    stats = audit(r, out)
    stats.update(
        task="standing_shoulder_abduction",
        seed=seed,
        seconds_active=motion["motion_s"],
        sweep_deg=motion["target_sweep_deg"],
    )
    if stats["completed"]:
        stats["primary"] = "shoulder_r.abduction"
        i = r.names.index(stats["primary"])
        stats["rms_deg"] = float(
            np.sqrt(np.mean(np.degrees(out["q"][:, i] - out["ref"][:, 10 + i]) ** 2))
        )
    if stats["passed"]:
        # Compare the same normalized shoulder-to-wrist chord descriptor on
        # simulated sites. Measure the independent dynamics output, not targets.
        idx = np.rint((PAD + PHASE * motion["motion_s"]) * 500).astype(int)
        d = mj.MjData(r.m)
        vectors = []
        for i in idx:
            d.qpos[:] = out["q"][i]
            mj.mj_forward(r.m, d)
            v = d.site("wrist_r").xpos - d.site("shoulder_r").xpos
            vectors.append(v / np.linalg.norm(v))
        theta = np.degrees(np.arccos(np.clip(np.array(vectors) @ vectors[0], -1, 1)))
        if include_profile:
            stats["simulated_profile"] = (theta / theta.max()).tolist()
        stats["realized_sweep_deg"] = float(theta.max())
        stats["shape_rmse"] = float(
            np.sqrt(np.mean((theta / theta.max() - motion["normalized_profile"]) ** 2))
        )
    if folder is not None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=False)
        cfg = {
            "standing_template": asdict(c),
            "exercise": stats["task"],
            "motion": motion,
            "padding_s": PAD,
            "fps": 30,
        }
        for name, value in [("config", cfg), ("metrics", stats)]:
            (path / f"{name}.json").write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n"
            )
        if stats["passed"]:
            rig = sample(r, out, 30)
            rig["movement"] = stats["task"]
            np.savez_compressed(path / "rig.npz", **rig)
            np.savez_compressed(
                path / "dynamics.npz",
                **out,
                joint_names=r.names,
                actuators=[r.m.actuator(i).name for i in range(r.m.nu)],
            )
    return stats
