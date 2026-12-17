"""Rebuild image and flow arrays from compact activity exports and verify intensities."""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from dynamics_study.extension import challenge
from dynamics_study.observe import truth

from .render import reference


def rebuild(pair):
    src, dst = pair
    cv.setNumThreads(1)
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    if not meta["passed"] or "camera" not in meta:
        raise ValueError(f"No reference available for {src}")
    if dst.exists():
        raise FileExistsError(dst)
    with np.load(src / "rig.npz", allow_pickle=False) as pack:
        rig = dict(pack)
    cam = meta["camera"]
    ref, _ = reference(rig, cam["appearance"], cam["yaw"])
    obs, mask = challenge(ref["clean"], ref["mask"], meta["seed"], meta["observation"])
    ref.update(mask=mask, observed=obs)
    y = truth(ref["ids"], ref["flow"], ref["valid"])
    expected = np.loadtxt(
        src / "reference.csv", skiprows=1, delimiter=",", usecols=(2, 3, 4, 5)
    )
    np.testing.assert_allclose(
        y, expected[:, :3], rtol=1e-3, atol=1e-4, err_msg=str(src)
    )
    np.testing.assert_array_equal(
        ref["valid"].sum(axis=(1, 2)), expected[:, 3], err_msg=str(src)
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        trial = Path(tmp) / "rebuilt"
        trial.mkdir()
        for name in (
            "rig.npz",
            "metadata.json",
            "reference.csv",
            "preview.mp4",
            "observed.mp4",
        ):
            if (src / name).is_file():
                shutil.copyfile(src / name, trial / name)
        np.savez_compressed(trial / "reference.npz", **ref)
        trial.rename(dst)
    return str(src)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = args.input.resolve()
    target = args.output.resolve()
    if args.workers < 1 or target.exists() or target.is_relative_to(root):
        parser.error(
            "Use at least one worker and a new output folder outside the input"
        )
    pairs = [
        (p.parent, target / p.parent.relative_to(root))
        for p in sorted(root.rglob("metadata.json"))
    ]
    if not pairs:
        parser.error("No trials found")
    with ProcessPoolExecutor(args.workers) as pool:
        for i, case in enumerate(pool.map(rebuild, pairs), 1):
            print(f"{i}/{len(pairs)} verified {case}", flush=True)


if __name__ == "__main__":
    main()
