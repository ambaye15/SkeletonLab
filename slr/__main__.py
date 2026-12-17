"""Local simulation, rendering, measurement and diagnostics."""

import argparse, json
from pathlib import Path
from dataclasses import replace
import cv2, numpy as np
from .motion import Case, run_motion, DOF_IDS
from .bundle import write_clip, dump
from .evaluate import evaluate
from .targets import TASKS, SEATED, PRIMARY
from .examples import preset


def select(task, fit, seed):
    import pandas as pd

    root = Path(__file__).resolve().parents[1] / "results"
    w = pd.read_csv(root / "weights.csv")
    w = w[(w.task == task) & (w.fit == fit)]
    if w.empty:
        raise ValueError("Calibrated presets are available for flap and rock")
    rng = np.random.default_rng(seed)
    k = rng.choice(w.seed, p=w.weight / w.weight.sum())
    b = pd.read_csv(root / "bank.csv")
    row = b[(b.seed == k) & (b.task == task)].iloc[0]
    return Case(
        movement=task,
        room="studio",
        seed=int(k),
        fps=15,
        seconds=5,
        width=160,
        height=144,
        view=float(rng.choice([0, 40, 80])),
        **{
            n: float(row[n])
            for n in (
                "rate",
                "amplitude",
                "arms",
                "breadth",
                "scale",
                "stiffness",
                "variation",
            )
        },
    )


def diagnostic(m, c):
    i = DOF_IDS.index(PRIMARY[c.movement])
    err = np.rad2deg(m["q"][:, i] - m["q_target"][:, i])
    stats = dict(
        primary=PRIMARY[c.movement],
        rmse_deg=float(np.sqrt(np.mean(err**2))),
        seat_fraction=float((m["seat_force"] > 0).mean()),
        floor_fraction=float((m["floor_force"] > 0).mean()),
        minimum_height_m=float(m["q"][:, 1].min()),
        peak_assistance_N=float(np.linalg.norm(m["torque"][:, :3], axis=1).max()),
        peak_root_moment_Nm=float(np.linalg.norm(m["torque"][:, 3:6], axis=1).max()),
        max_vertical_assistance_N=float(abs(m["torque"][:, 1]).max()),
    )
    check = []
    if stats["rmse_deg"] > 5:
        check.append("Primary reference RMS error exceeds five degrees")
    if (
        c.backend == "mujoco"
        and stats["seat_fraction" if c.movement in SEATED else "floor_fraction"] < 0.99
    ):
        check.append("Primary contact absent in more than one percent of output frames")
    if c.backend == "kinematic":
        check.append("Kinematic playback has no force-based support")
    stats["warnings"] = check
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--renderer", choices=["fast", "blender", "physics"], default="fast")
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--sample",
        choices=["image", "joint"],
        help="Draw a configuration using the study-wide weights",
    )
    g.add_argument(
        "--scene", type=Path, help="Load a full scenario JSON instead of a preset"
    )
    g.add_argument(
        "--drive",
        type=Path,
        help="2-second CSV with columns time,value and values in [-1,1]",
    )
    p.add_argument("--draw", type=int, default=42)
    for name in [
        "view",
        "rate",
        "variation",
        "amplitude",
        "scale",
        "breadth",
        "arms",
        "seconds",
        "camera_sway_px",
        "stiffness",
    ]:
        p.add_argument("--" + name.replace("_", "-"), type=float)
    for name in ["width", "height", "fps", "seed"]:
        p.add_argument("--" + name, type=int)
    p.add_argument("--lighting", choices=["steady", "moving_shadow", "flicker"])
    p.add_argument("--room", choices=["studio", "classroom", "living_room"])
    p.add_argument("--passer", action="store_true", default=None)
    a = p.parse_args()
    cv2.setNumThreads(1)
    c = select(a.task, a.sample, a.draw) if a.sample else preset(a.task)
    if a.scene:
        c = Case(**json.loads(a.scene.read_text()))
        if c.movement != a.task:
            p.error("Task and JSON must agree")
    if a.drive:
        c = replace(c, seconds=4, fps=20, amplitude=10 if a.task == "rock" else 16)
    c = replace(
        c, **{n: v for n, v in vars(a).items() if n in vars(c) and v is not None}
    )
    q = None
    if a.drive:
        from .imitate import reference

        x = np.genfromtxt(a.drive, names=True, delimiter=",")
        q = reference(c, x["time"], x["value"])
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Use a new or empty output directory")
    if a.renderer == "physics":
        a.out.mkdir(parents=True, exist_ok=True)
        c.save(a.out / "scenario.json")
        m = run_motion(c, q)
        np.savez_compressed(a.out / "physics.npz", **m)
        diag = diagnostic(m, c)
    else:
        write_clip(c, a.out, a.renderer, q)
        with np.load(a.out / "physics.npz") as m:
            diag = diagnostic(m, c)
        camera = "ransac_similarity" if c.camera_sway_px else "none"
        results = evaluate(a.out, camera=camera)
        for row in results["profiles"]:
            print("DIS with visible truth mask", row["dis_true_mask"])
    dump(a.out / "diagnostics.json", diag)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
