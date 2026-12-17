"""Draw a calibrated motor trial. Noise is applied after rendering and saved separately."""

import argparse, json, sys, subprocess, os
from pathlib import Path
from dataclasses import asdict, replace
import numpy as np
from .bank import TASKS, MODES, config, audit
from skeleton.simulate import Robot, sample
from motionlab.residual import perturb

ROOT = Path(__file__).resolve().parents[1]


def generate(
    task,
    folder,
    seed=140,
    style="fitted",
    fps=24,
    duration=5.0,
    rate=None,
    amplitude=None,
    render=False,
    yaw=None,
    size=480,
    samples=5,
    threads=4,
    model=ROOT / "study" / "best.json",
):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    if task == "both" and style == "fitted":
        style = "bio_linked"
    if style == "fitted":
        p = json.loads(model.read_text())[task]
        style = str(
            np.random.default_rng(497313 + seed).choice(list(p), p=list(p.values()))
        )
    allowed = {
        "flap": ["bio_balance", "bio_quiet", "coupled_high", "coupled_medium"],
        "rock": ["bio_guarded", "independent_medium"],
        "both": ["bio_exchange", "bio_settle", "bio_linked", "bio_separate"],
    }
    if task == "both" and style not in ["studio", *allowed[task]]:
        raise ValueError("Use a mixed controller")
    if task != "both" and style not in [
        *MODES,
        "bio_exchange",
        "bio_settle",
        "bio_burst",
        "bio_free",
        *allowed[task],
    ]:
        raise ValueError("Not supported for this task")
    c, draw = config(task, style, seed)
    c = replace(
        c,
        seconds=duration,
        rate=c.rate if rate is None else rate,
        amplitude=c.amplitude if amplitude is None else amplitude,
    )
    r = Robot(c, "muscle", adaptive=True, style=style, draw=draw)
    x = r.run()
    info = audit(r, x)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "metrics.json").write_text(json.dumps(info, indent=2))
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                case=asdict(c),
                seed=seed,
                style=style,
                fps=fps,
                draw=draw,
                yaw=yaw if yaw is not None else (14 if task == "flap" else 31),
                wardrobe=int(os.environ.get("WARDROBE", "0")) % 3,
                size=size,
                samples=samples,
            ),
            indent=2,
        )
    )
    if not info["passed"]:
        raise ValueError(
            "Mechanical guard failed. See metrics.json for the original trial."
        )
    rig = sample(r, x, fps)
    flex = np.stack(
        [x["q"][:, r.names.index("wrist_" + side + ".flexion")] for side in ("l", "r")],
        axis=1,
    )
    lag = np.maximum(0, np.rint(500 * rig["times"]).astype(int) - 25)
    # A passive visual detail, excluded from joint and mechanical metrics.
    curl = (
        0.24
        + 0.22 * np.tanh(flex[lag] * 1.7)
        + 0.05 * np.cos(3 * rig["times"][:, None])
    )
    np.savez_compressed(folder / "rig.npz", **rig, curl=curl, detail=True)
    np.savez_compressed(
        folder / "dynamics.npz",
        **x,
        joint_names=r.names,
        actuators=[r.m.actuator(i).name for i in range(r.m.nu)],
    )
    if render:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "skeleton.render",
                "--surface",
                str(folder),
                "--yaw",
                str(yaw if yaw is not None else (14 if task == "flap" else 31)),
                "--size",
                str(size),
                "--samples",
                str(samples),
                "--threads",
                str(threads),
            ],
            check=True,
        )
        with np.load(folder / "vision.npz") as z:
            h = float(
                np.median(
                    [max(np.ptp(v) + 1 for v in np.nonzero(m)) for m in z["mask"]]
                )
            )
            x = z["pose"]
        np.savez_compressed(
            folder / "observations.npz",
            projected=x,
            observed=perturb(x, h, seed + 21921),
            box_size=h,
            step=1.0,
            seed=seed + 21921,
        )
    print(task, style, info["max_rms"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("task", choices=(*TASKS, "both"))
    a.add_argument("folder", type=Path)
    a.add_argument(
        "--style",
        choices=(
            *MODES,
            "bio_exchange",
            "bio_settle",
            "bio_burst",
            "bio_balance",
            "bio_quiet",
            "bio_free",
            "coupled_high",
            "coupled_medium",
            "independent_medium",
            "bio_guarded",
            "bio_linked",
            "bio_separate",
            "fitted",
        ),
        default="fitted",
    )
    for k, v in [
        ("seed", 140),
        ("fps", 24),
        ("size", 480),
        ("samples", 5),
        ("threads", 4),
    ]:
        a.add_argument("--" + k, type=int, default=v)
    a.add_argument("--duration", type=float, default=5.0)
    a.add_argument("--model", type=Path, default=ROOT / "study" / "best.json")
    for k in ["yaw", "rate", "amplitude"]:
        a.add_argument("--" + k, type=float)
    a.add_argument("--render", action="store_true")
    p = a.parse_args()
    if p.duration < 2.5 or not 12 <= p.fps <= 120:
        a.error("Use at least 2.5 s and a frame rate of 12 to 120 Hz")
    generate(**vars(p))
