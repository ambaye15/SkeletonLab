"""Build the browser demo from Panel A's archived benchmark and restored images.

Run from the repository root using
    python -m tools.site_trials ../everyday_data ../rebuilt/panel/A docs/assets/trials.js

WebP sheets and simplified observed-mask contours are for display only.
Numerical traces are taken from the CSVs and verified on original BGR frames.
The 59 measurements use source frames 0 through 58 of each 60-frame sequence.
"""

import argparse
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from dynamics_study.__main__ import measure
from dynamics_study.extension import challenge
from dynamics_study.observe import extract, truth

TASKS = ("flap", "rock", "both", "wipe", "walk", "quiet_stand")
VIEWS = ("clean", "sensor", "moving", "unseen", "compound")
MAX_BYTES = 7_000_000


def read_rows(path):
    by_case = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["task"] in TASKS and row["view"] in VIEWS:
                by_case[row["task"], row["view"]].append(row)
    return by_case


def outlines(mask):
    """Find exterior contours and holes. Draw closed paths with even-odd fill."""
    # Doubling the raster first allows pixel *edges* instead of centers as vertices.
    zoom = cv.resize(mask, (320, 320), interpolation=cv.INTER_NEAREST)
    paths, _ = cv.findContours(zoom, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    edges = [(p + 1) // 2 for p in paths]
    if not edges:
        raise ValueError("Empty observation mask")
    # Check center-sampled polygon coverage. Retain extra detail on thin limbs.
    for eps in (0.75, 0.45, 0):
        rings = [cv.approxPolyDP(p, eps, True) for p in edges]
        rings = [r for r in rings if len(r) >= 3]
        filled = np.zeros((640, 640), np.uint8)
        cv.fillPoly(filled, [4 * r for r in rings], 1)
        raster = filled[2::4, 2::4]
        iou = np.count_nonzero(mask & raster) / np.count_nonzero(mask | raster)
        if iou >= 0.965:
            return [r[:, 0].tolist() for r in rings], iou
    raise ValueError("Observed mask outline could not be represented accurately")


def sheet(frames):
    """Six rows of ten unscaled BGR frames, in playback order."""
    if frames.shape != (60, 160, 160, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected 60 160×160 BGR frames")
    return (
        frames.reshape(6, 10, 160, 160, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(960, 1600, 3)
    )


def encode(sprite, quality):
    ok, buf = cv.imencode(".webp", sprite, [cv.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("WebP encoding failed")
    restored = cv.imdecode(buf, cv.IMREAD_COLOR)
    if restored.shape != sprite.shape or cv.PSNR(sprite, restored) < 27:
        raise ValueError("Unexpected sprite dimensions or excessive compression")
    return "data:image/webp;base64," + base64.b64encode(buf).decode("ascii")


def verify(score, rows, meta, view, y, observed, masks):
    """Verify clip identity, time, units, model routing and all retained measurements."""
    task = meta["task"]
    if len(rows) != 59 or int(score["pairs"]) != 59:
        raise ValueError(f"Incomplete benchmark for {task}/{view}")
    for row in [score, *rows]:
        if (
            row["case"] != task
            or row["task"] != task
            or row["view"] != view
            or int(row["seed"]) != meta["seed"]
        ):
            raise ValueError(f"Case mismatch for {task}/{view}")
    rows = sorted(rows, key=lambda row: int(row["pair"]))

    def series(key):
        return np.array([float(row[key]) for row in rows])

    np.testing.assert_array_equal(series("pair"), np.arange(59))
    np.testing.assert_allclose(series("time_s"), np.arange(59) / 12, atol=1e-8, rtol=0)
    ref, dis, adaptive = map(series, ("reference", "dis", "switch"))
    np.testing.assert_allclose(ref, y, rtol=1e-6, atol=1e-8)
    for key, values in [("dis", dis), ("switch", adaptive)]:
        err = values - ref
        np.testing.assert_allclose(err, series(key + "_error"), atol=2e-9, rtol=1e-7)
        np.testing.assert_allclose(
            np.mean(abs(err)), float(score[key + "_mae"]), atol=2e-9, rtol=1e-7
        )
    # Only the observed movie and its perturbed masks enter the frozen estimators.
    replay, check = measure(extract(observed, masks))
    np.testing.assert_allclose(dis, replay["raw"][:, 0], atol=3e-6, rtol=1e-5)
    np.testing.assert_allclose(adaptive, replay["switch"][:, 0], atol=3e-6, rtol=1e-5)
    warn = check["warn"]
    if str(warn) != score["warn"] or score["selection"] != check["selection"]:
        raise ValueError(f"Warning or estimator mismatch for {task}/{view}")
    return {
        "dis": dis.tolist(),
        "adaptive": adaptive.tolist(),
        "ref": ref.tolist(),
        "disMae": float(score["dis_mae"]),
        "adaptiveMae": float(score["switch_mae"]),
        "warn": warn,
        "model": score["selection"],
    }


def build(data, panel, output):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    scores = read_rows(data / "benchA" / "scores.csv")
    traces = read_rows(data / "benchA" / "traces.csv")
    payload = {}
    sheets = {}
    minimum_iou = 1.0
    for task in TASKS:
        folder = panel / task
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if meta["task"] != task or meta["passed"] is not True:
            raise ValueError(f"Invalid Panel A trial {task}")
        with np.load(folder / "reference.npz", allow_pickle=False) as source:
            frames, ids = source["clean"], source["ids"]
            y = truth(ids, source["flow"], source["valid"])[:, 0]
            # Source times are rounded to the simulator's 500 Hz integration grid.
            np.testing.assert_allclose(
                source["times"], np.arange(60) / 12, atol=0.00101, rtol=0
            )
        payload[task] = {}
        for view in VIEWS:
            k = (task, view)
            (score,) = scores[k]
            obs, masks = challenge(
                frames, (ids > 0).astype("uint8"), meta["seed"], view
            )
            record = verify(score, traces[k], meta, view, y, obs, masks)
            rings, ious = zip(*(outlines(m) for m in masks))
            minimum_iou = min(minimum_iou, min(ious))
            sheets[k] = sheet(obs)
            payload[task][view] = {"img": "", "mask": rings, **record}
        print(f"{task} verified all {len(VIEWS)} views", flush=True)
    for quality in (73, 68, 63, 58, 53):
        for (task, view), sprite in sheets.items():
            payload[task][view]["img"] = encode(sprite, quality)
        js = (
            "window.SL_TRIALS="
            + json.dumps(payload, separators=(",", ":"), allow_nan=False)
            + ";\n"
        )
        if len(js.encode("utf-8")) < MAX_BYTES:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(js.encode("utf-8"))
            print(
                f"{output}  {output.stat().st_size:,} bytes  WebP {quality}  minimum mask IoU {minimum_iou:.4f}"
            )
            return
    raise ValueError("Demo exceeds 7 MB at all permitted WebP qualities")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("data", type=Path, help="Data root containing benchA")
    p.add_argument(
        "panel", type=Path, help="Restored panel/A folder containing task directories"
    )
    p.add_argument("output", type=Path, help="Destination JavaScript file")
    args = p.parse_args()
    build(args.data, args.panel, args.output)


if __name__ == "__main__":
    main()
