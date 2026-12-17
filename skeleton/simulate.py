"""Export muscle activations, generalized coordinates, ground forces and rig samples."""

from .dynamics import Robot, preset, mj, np
from dataclasses import replace
from slr.targets import PRIMARY, TASKS
from pathlib import Path
import json, argparse
from dataclasses import asdict


def sample(robot, out, fps):
    m = robot.m
    d = mj.MjData(m)
    c = robot.c
    idx = np.rint(np.arange(round(c.seconds * fps)) * 500 / fps).astype(int)
    pos = []
    rot = []
    sites = []
    for i in idx:
        d.qpos[:] = out["q"][i]
        mj.mj_forward(m, d)
        pos.append(d.xpos.copy())
        rot.append(d.xmat.reshape(-1, 3, 3).copy())
        sites.append(d.site_xpos.copy())
    return dict(
        arms=c.arms,
        breadth=c.breadth,
        times=out["time"][idx],
        pos=np.array(pos),
        rot=np.array(rot),
        sites=np.array(sites),
        site_names=np.array([m.site(i).name for i in range(m.nsite)]),
        bones=np.array([m.body(i).name for i in range(m.nbody)]),
        fps=fps,
        movement=c.movement,
    )


def examine(robot, out):
    c = robot.c
    result = dict(
        task=c.movement, completed=len(out.get("time", [])) == round(500 * c.seconds)
    )
    if not out:
        return result
    y = out["q"][:, 1]
    tau = out["tau"]
    feet = out["feet"]
    load = out["support"]
    assert (
        abs(tau[:, :6]).max() == 0
        and not np.any(out["applied"])
        and not np.any(out["external"])
    )
    a = out["activation"]
    slip = np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0), axis=-1) * 500
    keep = (load[1:, :2] > 40) & (load[:-1, :2] > 40)
    stable = (load[:, 2] if robot.seat else load[:, :2].sum(1)) > 5
    result.update(
        seconds=len(y) / 500,
        minimum_height=float(y.min()),
        height_range=float(np.ptp(y)),
        peak_base_tilt_deg=float(
            np.rad2deg(np.linalg.norm(out["q"][:, 4:6], axis=1)).max()
        ),
        forward_m=float(out["com"][-1, 2] - out["com"][0, 2]),
        support=float(stable.mean()),
        seat_fraction=float((load[:, 2] > 5).mean()),
        left_fraction=float((load[:, 0] > 5).mean()),
        right_fraction=float((load[:, 1] > 5).mean()),
        zero_root_assistance=True,
        activation_peak=float(a.max()) if a.size else None,
        slip_p95_cm_s=float(100 * np.quantile(slip[keep], 0.95))
        if keep.any()
        else None,
    )
    if c.movement == "walk":
        land = []
        for side in [0, 1]:
            swing = feet[:, side, 1] > 0.076
            land.extend(
                [
                    (int(i), side)
                    for i in np.flatnonzero(swing[:-1] & ~swing[1:])
                    if i >= 25 and np.all(swing[i - 24 : i])
                ]
            )
        seq = [k for i, k in sorted(land)]
        result.update(
            completed_swings=len(seq),
            alternating=all(x != z for x, z in zip(seq, seq[1:])),
            foot_rms_mm=float(
                1000
                * np.sqrt(
                    np.mean(
                        np.sum(
                            (feet - out["ref"][:, 3:9].reshape(-1, 2, 3)) ** 2, axis=2
                        )
                    )
                )
            ),
        )
    else:
        i = robot.names.index(PRIMARY[c.movement])
        result.update(
            primary=PRIMARY[c.movement],
            rms_deg=float(
                np.sqrt(
                    np.mean(np.rad2deg(out["q"][:, i] - out["ref"][:, 10 + i]) ** 2)
                )
            ),
        )
    return result


def make(
    c,
    folder,
    fps=24,
    mode="muscle",
    steps=6,
    stride=0.22,
    period=0.62,
    full=True,
    adaptive=False,
    toe=False,
    style=None,
    draw=0,
):
    r = Robot(c, mode, steps, stride, period, adaptive, toe, style, draw)
    x = r.run()
    stats = examine(r, x)
    if folder is not None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        config = dict(
            case=asdict(c),
            fps=fps,
            mode=mode,
            steps=steps,
            stride=stride,
            period=period,
            adaptive=adaptive,
            toe=toe,
            style=style,
            draw=draw,
        )
        (folder / "metrics.json").write_text(json.dumps(stats, indent=2))
        (folder / "config.json").write_text(json.dumps(config, indent=2))
        if stats["completed"]:
            np.savez_compressed(folder / "rig.npz", **sample(r, x, fps))
            if full:
                np.savez_compressed(
                    folder / "dynamics.npz",
                    **x,
                    joint_names=r.names,
                    actuators=[r.m.actuator(i).name for i in range(r.m.nu)],
                )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("folder", type=Path)
    p.add_argument("--toe", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--mode", choices=["muscle", "motor"], default="muscle")
    for n in ["amplitude", "variation", "rate", "breadth", "arms"]:
        p.add_argument("--" + n, type=float)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--sample",
        choices=["image", "joint"],
        help="Transfer timing, angle and upper-body proportions from a previous calibration draw",
    )
    p.add_argument("--draw", type=int, default=42)
    p.add_argument("--stride", type=float, default=0.22)
    p.add_argument("--period", type=float, default=0.62)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--fps", type=int, default=24)
    a = p.parse_args()
    if a.folder.exists() and any(a.folder.iterdir()):
        p.error("Please choose a fresh output path")
    if a.steps * a.period > 4.6 or not (
        1 <= a.steps <= 12 and 0.2 <= a.period <= 2 and 0.01 <= a.stride <= 0.42
    ):
        p.error("Use a gait that fits within 4.6 seconds")
    if not 1 <= a.fps <= 120:
        p.error("Choose an output FPS from 1 to 120")
    base = preset(a.task)
    if a.sample:
        from slr.__main__ import select

        if a.task not in ["flap", "seated_flap", "rock"]:
            p.error("Sample only rock or flap")
        selected = select(
            "flap" if a.task == "seated_flap" else a.task, a.sample, a.draw
        )
        base = replace(
            base,
            **{
                n: getattr(selected, n)
                for n in ["rate", "amplitude", "seed", "arms", "breadth", "variation"]
            },
        )
    c = replace(
        base,
        **{
            n: v
            for n, v in vars(a).items()
            if n in ("rate", "amplitude", "seed", "variation", "arms", "breadth")
            and v is not None
        },
    )
    print(
        make(
            c,
            a.folder,
            a.fps,
            a.mode,
            a.steps,
            a.stride,
            a.period,
            adaptive=a.adaptive,
            toe=a.toe,
        )
    )
