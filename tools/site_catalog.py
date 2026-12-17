"""Build the public gallery from the compact everyday dataset.

Run from the repository root with
    python -m tools.site_catalog ../everyday_data docs/assets

The script copies panel A previews byte for byte. It reads 59 samples of
projected speed from regions/frames.csv in nominal 12 Hz pair order. A pair at
index k starts at video frame 2k. The p75 for each body region uses visible
silhouette heights per second. Unobserved regions stay null. Thumbnail crops
and poster times affect only the gallery illustrations.
"""

import argparse
import base64
import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np

_REGIONS = ("whole", "hands", "trunk")
_FULL_BODY = {"Walking", "Balance", "Bending", "Chair transfers", "Quiet posture"}
# Zero-based preview frames that show a distinctive part of the motion.
_POSTERS = {
    "flap": 39,
    "rock": 46,
    "both": 74,
    "seated_flap": 81,
    "wave": 60,
    "point": 88,
    "stop_signal": 80,
    "drink": 56,
    "drum_pads": 51,
    "pour": 55,
    "eat": 39,
    "wipe": 74,
    "pick_place": 51,
    "sit_down": 53,
    "stand_up": 65,
    "rise_sit": 31,
    "sit_rise": 44,
}


def _rows(file):
    with file.open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def _flag(value):
    if value not in ("True", "False"):
        raise ValueError(f"Expected True or False, got {value!r}")
    return value == "True"


def _read_frames(path):
    frames = {}
    for row in _rows(path):
        key = row["case"]
        if not key.startswith("A/"):
            continue
        if key != "A/" + row["task"]:
            raise ValueError(f"Inconsistent case identifier {key}")
        frames.setdefault(row["task"], []).append(row)
    return frames


def _traces(folder, meta, frames):
    rows = sorted(frames, key=lambda row: int(row["pair"]))
    refs = list(_rows(folder / "reference.csv"))
    if len(refs) != 59 or len(rows) != len(refs) or meta["pairs"] != len(refs):
        raise ValueError(f"{folder} needs 59 pair measurements")
    out = {region: [] for region in _REGIONS}
    for k, (row, ref) in enumerate(zip(rows, refs, strict=True)):
        where = f"{folder.name}, pair {k}"
        # Rig times use the 500 Hz solver clock and may deviate from nominal
        # video times by up to half a solver step.
        if (
            int(row["pair"]) != k
            or ref["task"] != folder.name
            or int(row["seed"]) != meta["seed"]
            or row["family"] != meta["family"]
            or row["posture"] != meta["posture"]
            or not math.isclose(float(ref["time_s"]), k / 12, abs_tol=1e-8)
            or not math.isclose(float(row["time_s"]), k / 12, abs_tol=0.00101)
            or not math.isclose(float(row["end_time_s"]), (k + 1) / 12, abs_tol=0.00101)
        ):
            raise ValueError(f"Mismatched trial or timing at {where}")
        for region in _REGIONS:
            support = int(row[region + "_pixels"])
            raw = row[region + "_p75"]
            if support == 0 and not raw and region != "whole":
                out[region].append(None)
                continue
            value = float(raw)
            if support < 1 or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {region} measurement at {where}")
            out[region].append(value)
        if int(row["whole_pixels"]) != int(ref["supported_pixels"]) or not math.isclose(
            out["whole"][-1], float(ref["whole"]), rel_tol=1e-6, abs_tol=1e-8
        ):
            raise ValueError(
                f"Whole-body measurement disagrees with reference at {where}"
            )
    return out


def _poster(folder, meta):
    """Choose a pose and compute the square framing from projected landmarks."""
    with np.load(folder / "rig.npz", allow_pickle=False) as rig:
        sites = rig["sites"]
        names = list(rig["site_names"])
        if str(rig["daily_task"]) != folder.name or len(sites) != 120:
            raise ValueError(f"Unexpected rig for {folder}")
    camera = meta["camera"]
    view = np.array(camera["world_to_camera"])
    positions = sites @ view[:3, :3].T + view[:3, 3]
    points = 0.5 + camera["focal_ratio"] * positions[:, :, :2] / positions[:, :, 2:]
    if not np.isfinite(points).all():
        raise ValueError(f"Undefined projection in {folder}")
    family = meta["family"]
    full = family in _FULL_BODY
    if folder.name in _POSTERS:
        frame = _POSTERS[folder.name]
    else:
        # Pick a clear pose in the active middle of the clip. For gait,
        # prefer separated feet. For gestures, use excursion from rest.
        if family == "Walking":
            diff = points[:, names.index("ankle_l")] - points[:, names.index("ankle_r")]
            score = np.linalg.norm(diff, axis=1)
        else:
            score = np.linalg.norm(points - points[0], axis=(1, 2))
        frame = 30 + int(np.argmax(score[30:90]))
    # Keep the figure's feet for lower-body movements. Frame hands, props
    # and head more closely for gestures, desk work and other arm movements.
    pose = points[frame] if full else points[frame, : names.index("hip_l")]
    low = pose.min(axis=0) - [0.075, 0.125]
    high = pose.max(axis=0) + [0.075, 0.060 if full else 0.095]
    if meta["props"]:
        high[1] = max(high[1], 0.62)
    extent = min(1.0, max(0.70 if full else 0.54, *(high - low)))
    corner = np.clip((low + high - extent) / 2, 0.0, 1.0 - extent)
    return frame, corner, extent


def _thumbnail(folder, meta):
    frame, corner, extent = _poster(folder, meta)
    cap = cv.VideoCapture(str(folder / "preview.mp4"))
    try:
        if cap.get(cv.CAP_PROP_FRAME_COUNT) != 120 or cap.get(cv.CAP_PROP_FPS) != 24:
            raise ValueError(f"Expected 120 frames at 24 Hz for {folder}")
        cap.set(cv.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok or image.shape[0] != image.shape[1]:
            raise ValueError(f"Cannot decode a square frame for {folder}")
    finally:
        cap.release()
    width = image.shape[0]
    side = round(width * extent)
    x, y = np.minimum(np.rint(width * corner).astype(int), width - side)
    crop = cv.resize(
        image[y : y + side, x : x + side], (200, 200), interpolation=cv.INTER_AREA
    )
    ok, encoded = cv.imencode(".webp", crop, [cv.IMWRITE_WEBP_QUALITY, 90])
    if not ok:
        raise ValueError(f"Cannot encode the poster for {folder}")
    return "data:image/webp;base64," + base64.b64encode(encoded).decode("ascii")


def _record(folder, row, frames):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if (
        any(
            row[k] != meta[k]
            for k in ("task", "title", "family", "posture", "description")
        )
        or bool(meta["props"]) != _flag(row["props"])
        or meta["passed"] is not True
        or meta["observation"] != "clean"
        or meta["measurement_hz"] != 12
        or meta["rig_hz"] != 24
        or meta["duration_s"] != 5
    ):
        raise ValueError(f"Catalog and trial metadata disagree for {folder}")
    return {
        "id": folder.name,
        **{key: row[key] for key in ("title", "family", "posture", "description")},
        "props": _flag(row["props"]),
        "mixable": _flag(row["mixable"]),
        "thumbnail": _thumbnail(folder, meta),
        "video": f"assets/clips/{folder.name}.mp4",
        **_traces(folder, meta, frames),
    }


def build(data, assets):
    """Write the JavaScript catalog and its clips in study catalog order."""
    data, assets = Path(data), Path(assets)
    panel = data / "panel" / "A"
    frames = _read_frames(data / "regions" / "frames.csv")
    rows = list(_rows(data / "study" / "catalog.csv"))
    tasks = [row["task"] for row in rows]
    if len(set(tasks)) != len(tasks) or not all(
        re.fullmatch("[a-z0-9_]+", task) for task in tasks
    ):
        raise ValueError("Expected unique task slugs")
    if (
        not rows
        or set(tasks) != set(frames)
        or set(tasks) != {f.parent.name for f in panel.glob("*/metadata.json")}
    ):
        raise ValueError(
            "Catalog, panel A and regional measurements must contain the same trials"
        )
    records = [_record(panel / row["task"], row, frames[row["task"]]) for row in rows]
    clips = assets / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        src, dst = panel / task / "preview.mp4", clips / f"{task}.mp4"
        shutil.copyfile(src, dst)
        if (
            hashlib.sha256(src.read_bytes()).digest()
            != hashlib.sha256(dst.read_bytes()).digest()
        ):
            raise OSError(f"Copy verification failed for {task}")
    body = json.dumps(records, separators=(",", ":"), allow_nan=False)
    script = assets / "catalog.js"
    script.write_text("window.SL_CATALOG=" + body + ";\n", encoding="utf-8")
    print(f"{script} contains {len(records)} trials and {len(records) * 59} pairs")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    build(args.data, args.assets)


if __name__ == "__main__":
    main()
