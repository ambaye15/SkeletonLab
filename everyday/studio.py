"""Render an everyday rig with Cycles. Outputs clip.mp4, vision.npz and rig.npz."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def validate_rig(path):
    with np.load(path, allow_pickle=False) as rig:
        n = len(rig["times"])
        if not n or int(rig["fps"]) <= 0:
            raise ValueError("Expected a nonempty motion and a positive frame rate")
        if "daily_task" not in rig:
            raise ValueError("Use skeleton.render for rigs without daily_task")
        p = len(rig["prop_label"])
        for key, shape in {
            "prop_label": (p,),
            "prop_kind": (p,),
            "prop_size": (p, 3),
            "prop_rgb": (p, 3),
            "prop_pose": (p, n, 4, 4),
        }.items():
            if rig[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        if not set(rig["prop_kind"]).issubset({"box", "sphere", "cylinder"}):
            raise ValueError("Expected box, sphere or cylinder as prop_kind")
        for key in ("prop_size", "prop_pose", "prop_rgb", "pos", "rot"):
            if not np.isfinite(rig[key]).all():
                raise ValueError(f"Nonfinite {key}")
        if (rig["prop_size"] <= 0).any():
            raise ValueError("Prop half extents must be positive")
        if (rig["prop_rgb"] < 0).any() or (rig["prop_rgb"] > 255).any():
            raise ValueError("Prop colors must lie in [0,255]")
        return n


def render(source, output, *, width=480, samples=3, yaw=23, threads=3, wardrobe=0):
    """Run a fixed, full-sequence camera and keep props out of the person mask."""
    if width < 64 or width % 2 or min(samples, threads) < 1 or not np.isfinite(yaw):
        raise ValueError(
            "Use an even width >=64, positive samples and threads, finite yaw"
        )
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a fresh or empty output directory: {output}")
    rig = source / "rig.npz"
    n = validate_rig(rig)
    for exe in ("blender", "ffmpeg"):
        if not shutil.which(exe):
            raise RuntimeError(f"{exe} is required on PATH")
    from skeleton.render import process

    stage = Path(__file__).resolve().parents[1] / "skeleton" / "stage.py"
    env = dict(os.environ, WARDROBE=str(wardrobe))
    env.pop("LABELS_ONLY", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        raw = Path(work) / "frames"
        ready = Path(work) / "ready"
        ready.mkdir()
        shutil.copyfile(rig, ready / "rig.npz")
        subprocess.run(
            [
                "blender",
                "-b",
                "-t",
                str(threads),
                "--python-exit-code",
                "1",
                "-P",
                str(stage),
                "--",
                str(ready / "rig.npz"),
                str(raw),
                "0",
                str(n),
                str(width),
                str(samples),
                str(yaw),
                str(threads),
            ],
            env=env,
            check=True,
        )
        process(raw, ready)
        if output.exists():
            for item in ready.iterdir():
                item.rename(output / item.name)
        else:
            ready.rename(output)
    return output / "clip.mp4"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--yaw", type=float, default=23)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--wardrobe", type=int, choices=(0, 1, 2), default=0)
    print(render(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
