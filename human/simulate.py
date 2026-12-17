"""Link a schedule to the guarded Skeleton Lab muscle simulations."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np


def _spine_peak(robot, out):
    """Peak of the central, detrended simulated spine pitch spectrum (Hz)."""
    from scipy.signal import periodogram

    y = out["q"][500:-500, robot.names.index("spine.pitch")]
    if len(y) < 1500:
        return None
    freq, power = periodogram(
        y, fs=500, window="hann", nfft=max(16384, len(y)), detrend="linear"
    )
    use = (freq > 0.25) & (freq < 2.0)
    return float(freq[use][np.argmax(power[use])])


def simulate(events, folder, fps=24, save_arrays=True):
    """Run separate trials. Retain failures, never redraw or silently remove them."""
    from robust.bank import audit, config
    from skeleton.simulate import Robot, sample

    if not 1 <= fps <= 120:
        raise ValueError("Use 1 to 120 Hz for exported rig samples")
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "schedule.json").write_text(json.dumps(events, indent=2))
    outcomes = []
    mixture = json.loads(
        (Path(__file__).resolve().parents[1] / "study" / "best.json").read_text()
    )
    for j, event in enumerate(events):
        task = event["task"]
        seed = int(event["motor_seed"])
        style = "bio_linked"
        if task != "both":
            w = mixture[task]
            style = str(
                np.random.default_rng(497313 + seed).choice(list(w), p=list(w.values()))
            )
        c, draw = config(task, style, seed)
        c = replace(
            c,
            seconds=event["simulation_s"],
            arms=event["arms"],
            breadth=event["breadth"],
            rate=event["rock_proxy_hz"] if task == "rock" else c.rate,
        )
        dest = folder / f"trial_{j:03d}"
        dest.mkdir()
        settings = {
            "case": asdict(c),
            "seed": seed,
            "style": style,
            "draw": draw,
            "fps": fps,
            "adaptive": True,
            "mode": "muscle",
        }
        (dest / "config.json").write_text(json.dumps(settings, indent=2))
        robot = Robot(c, "muscle", adaptive=True, style=style, draw=draw)
        x = robot.run()
        info = audit(robot, x)
        info["command_hz"] = c.rate
        info["spine_pitch_peak_hz"] = None
        if info["passed"]:
            if task == "rock":
                info["spine_pitch_peak_hz"] = _spine_peak(robot, x)
            if save_arrays:
                np.savez_compressed(dest / "rig.npz", **sample(robot, x, fps))
                np.savez_compressed(
                    dest / "dynamics.npz",
                    **x,
                    joint_names=robot.names,
                    actuators=[robot.m.actuator(i).name for i in range(robot.m.nu)],
                )
        (dest / "metrics.json").write_text(json.dumps(info, indent=2))
        outcomes.append(info)
    return outcomes
