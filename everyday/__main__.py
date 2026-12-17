"""Create single trials, matched sets or continuous activity sequences."""

import argparse
import csv
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from .core import catalog, simulate
from .render import movie, preview, reference

VIEWS = ("clean", "sensor", "moving", "unseen", "compound")


def create(
    tasks,
    out,
    *,
    seed=42,
    side="r",
    appearance=None,
    yaw=-28.0,
    view="clean",
    arms=1.0,
    breadth=1.0,
    dynamics=False,
    no_video=False,
    rig_only=False,
):
    """Write a new, portable trial folder. No files are replaced."""
    cv.setNumThreads(1)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    if appearance is None:
        appearance = seed
    if not (0 <= appearance <= 10_000_000 and -85 <= yaw <= 85):
        raise ValueError(
            "Use an appearance in 0..10000000 and a yaw in -85..85 degrees"
        )
    if view not in VIEWS:
        raise ValueError(view)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A staging directory prevents half-written camera or model files being taken for a trial.
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / "trial"
        tmp.mkdir()
        rig, meta, *rest = simulate(tasks, seed, side, arms, breadth, dynamics=dynamics)
        np.savez_compressed(tmp / "rig.npz", **rig)
        if rest:
            np.savez_compressed(tmp / "dynamics.npz", **rest[0])
        if meta["passed"] and not rig_only:
            from dynamics_study.extension import challenge
            from dynamics_study.observe import truth

            ref, camera = reference(rig, appearance, yaw)
            meta.update(camera=camera, observation=view)
            obs, mask = challenge(ref["clean"], ref["mask"], seed, view)
            # mask always matches the selected observation; ids remain the original reference.
            ref.update(mask=mask, observed=obs)
            y = truth(ref["ids"], ref["flow"], ref["valid"])
            if not np.isfinite(y).all():
                raise ValueError("No valid reference on at least one image region")
            np.savez_compressed(tmp / "reference.npz", **ref)
            times = np.arange(len(y)) / 12
            labels = np.empty(len(y), dtype="U60")
            for event in meta["segments"]:
                labels[(times >= event["start"]) & (times < event["stop"])] = event[
                    "task"
                ]
            with (tmp / "reference.csv").open("w", newline="") as file:
                rows = csv.writer(file)
                rows.writerow(
                    [
                        "time_s",
                        "task",
                        "whole",
                        "image_left",
                        "image_right",
                        "supported_pixels",
                    ]
                )
                for j, row in enumerate(y):
                    rows.writerow(
                        [times[j], labels[j], *row, int(ref["valid"][j].sum())]
                    )
            meta.update(mean_intensity=float(y[:, 0].mean()), pairs=len(y))
            if not no_video:
                movie(tmp / "preview.mp4", preview(rig, appearance, yaw), 24)
                if view != "clean":
                    movie(tmp / "observed.mp4", obs, 12)
        (tmp / "metadata.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        tmp.rename(out)
    return meta


def one(job):
    slug, folder, options = job
    try:
        m = create(slug, folder, **options)
        return {
            "task": slug,
            "passed": m["passed"],
            "mean_intensity": m.get("mean_intensity"),
            "error": "" if m["passed"] else "Mechanical audit failed",
        }
    except Exception as exc:  # noqa: BLE001 - log each failed batch member and exit nonzero
        return {
            "task": slug,
            "passed": False,
            "mean_intensity": None,
            "error": str(exc),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="Show the activity catalog")
    ls.add_argument("--json", action="store_true")
    trial = sub.add_parser("trial", help="One five-second motion")
    trial.add_argument("task")
    batch = sub.add_parser(
        "batch", help="Generate the whole catalog or a specified subset"
    )
    batch.add_argument("--tasks", nargs="+")
    batch.add_argument("--workers", type=int, default=2)
    seq = sub.add_parser(
        "sequence", help="Blend compatible commands within a single physical simulation"
    )
    for p in [trial, batch, seq]:
        p.add_argument("out", type=Path)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--side", choices=["l", "r"], default="r")
        p.add_argument(
            "--appearance",
            type=int,
            help="Clothing, skin and room seed. Defaults to motor seed.",
        )
        p.add_argument(
            "--yaw", type=float, default=-28.0, help="Camera yaw in degrees, within ±85"
        )
        p.add_argument("--arms", type=float, default=1.0)
        p.add_argument("--breadth", type=float, default=1.0)
        p.add_argument("--view", choices=VIEWS, default="clean")
        p.add_argument(
            "--no-video",
            action="store_true",
            help="Export arrays and tables without encoding video",
        )
        p.add_argument(
            "--rig-only", action="store_true", help="Skip all camera processing"
        )
        p.add_argument(
            "--dynamics", action="store_true", help="Retain 500 Hz solver logs"
        )
    seq.add_argument("actions", nargs="+")
    a = parser.parse_args()
    entries = catalog()
    choices = [r["task"] for r in entries]
    if a.command == "list":
        if a.json:
            print(json.dumps(entries, indent=2))
        else:
            print(f"{'ID':<21}{'Family':<21}{'Pose':<10}{'Mix':5}Activity")
            for r in entries:
                print(
                    f"{r['task']:<21}{r['family']:<21}{r['posture']:<10}{'yes' if r['mixable'] else '-':5}{r['title']}"
                )
        return
    if a.out.exists():
        parser.error("Choose a fresh output path")
    opts = {
        k: v
        for k, v in vars(a).items()
        if k not in ("command", "task", "out", "actions", "workers", "tasks")
    }
    if a.command == "batch":
        slugs = a.tasks or choices
        if (
            a.workers < 1
            or len(slugs) != len(set(slugs))
            or not set(slugs).issubset(choices)
        ):
            parser.error("Choose distinct activity IDs and at least one worker")
        a.out.mkdir(parents=True)
        jobs = [(k, a.out / k, opts) for k in slugs]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = []
            for row in ex.map(one, jobs):
                rows.append(row)
                print(row["task"], "OK" if row["passed"] else row["error"], flush=True)
        with (a.out / "index.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if not all(row["passed"] for row in rows):
            raise SystemExit("Some trials failed. See index.csv.")
        return
    if a.command == "sequence" and len(a.actions) < 2:
        parser.error("Provide at least two action IDs")
    try:
        m = create(a.task if a.command == "trial" else a.actions, a.out, **opts)
    except ValueError as e:
        parser.error(str(e))
    if not m["passed"]:
        raise SystemExit(
            "Mechanical audit failed. Only the rig and diagnostic files were retained."
        )
    print(m["title"], a.out)


if __name__ == "__main__":
    main()
