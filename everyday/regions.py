"""Regional movement references from the simulated body surfaces and 3D rig.

frames.csv reports 12 Hz displacements. Each region's p75 is divided by the same
source silhouette height, in visible heights/s. Missing support stays blank.
kinematics.csv reports native 24 Hz rig samples. Wrist path lengths are 3D
world-coordinate polyline lengths in metres, including whole-body translation.
Trunk flexion is forward root-to-chest inclination from vertical in the world
sagittal plane, in degrees. Clips and segments summarize their own samples.
"""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from dynamics_study.scene import geometry

REGIONS = {
    "whole": (),
    "head": ("headbody",),
    "trunk": ("base", "torso"),
    "left_arm": ("upperarm_l", "forearm_l"),
    "right_arm": ("upperarm_r", "forearm_r"),
    "left_hand": ("handbody_l",),
    "right_hand": ("handbody_r",),
    "hands": ("handbody_l", "handbody_r"),
    "left_leg": ("thighbody_l", "shinbody_l"),
    "right_leg": ("thighbody_r", "shinbody_r"),
    "left_foot": ("foot_l",),
    "right_foot": ("foot_r",),
    "feet": ("foot_l", "foot_r"),
}
SIDES = {"left": "l", "right": "r"}


def owner_labels(rig):
    """Map every render ID back to the anatomical parent, including fingers and eyes."""
    names = list(map(str, rig["bones"]))
    expected = {"world", *(bone for group in REGIONS.values() for bone in group)}
    if len(names) != 16 or names[0] != "world" or set(names) != expected:
        raise ValueError("Unexpected rig skeleton")
    # Match everyday.render.layout. The standing asset also covers the walking rig.
    extra = geometry(str(rig["movement"]) == "rock")["extras"]
    labels = names.copy()
    for parent, side, *_ in extra:
        label = names[int(parent)]
        expected_parent = {1: "handbody_l", -1: "handbody_r", 0: "headbody"}
        if expected_parent.get(side) != label:
            raise ValueError("Rig and mesh disagree on finger or facial attachments")
        labels.append(label)
    return np.array(labels)


def surface_stats(ids, flow, valid, labels):
    """Speed quantiles on supported pixels. The height uses all source person pixels."""
    n = len(ids)
    if (
        ids.ndim != 3
        or ids.dtype != np.uint8
        or valid.shape != ids[:-1].shape
        or flow.shape != (*valid.shape, 2)
        or n < 2
    ):
        raise ValueError(
            "Expected N person label images and N-1 displacement/visibility images"
        )
    if ids.max() >= len(labels):
        raise ValueError("Unexpected surface ID in the actor map. Keep props separate.")
    membership = {k: np.isin(labels, group) for k, group in REGIONS.items()}
    membership["whole"] = labels != "world"
    rows = []
    for owners, u, v in zip(ids[:-1], flow, valid, strict=True):
        y = np.flatnonzero((owners > 0).any(1))
        h = int(y[-1] - y[0] + 1) if len(y) else 0
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite visibility")
        keep = (owners > 0) & (v > 0)
        parts = owners[keep]
        speed = (
            np.linalg.norm(u[keep].astype(np.float32), axis=-1) * (12.0 / h)
            if h
            else np.empty(0)
        )
        if not np.isfinite(speed).all():
            raise ValueError("Nonfinite displacement on visible person")
        row = {"height_px": h}
        for key, lookup in membership.items():
            values = speed[lookup[parts]]
            row[key + "_pixels"] = len(values)
            row[key + "_p75"] = (
                float(np.float32(np.percentile(values, 75))) if len(values) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def kinematics(rig):
    """Native rig samples and outgoing steps. The last pose has no outgoing step."""
    t = np.asarray(rig["times"], float)
    names = list(map(str, rig["site_names"]))
    bones = list(map(str, rig["bones"]))
    xyz = np.asarray(rig["sites"], float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or xyz.shape != (len(t), len(names), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid rig times or site positions")
    pts = {k: xyz[:, names.index(k)] for k in ("root", "chest", "wrist_l", "wrist_r")}
    axis = pts["chest"] - pts["root"]
    if np.any(np.hypot(axis[:, 1], axis[:, 2]) < 1e-10):
        raise ValueError("Undefined root-to-chest direction")
    angle = np.rad2deg(np.unwrap(np.arctan2(axis[:, 2], axis[:, 1])))
    out = {"time_s": t, "trunk_flexion_deg": angle}
    for side, suffix in SIDES.items():
        wrist = pts["wrist_" + suffix]
        if not np.allclose(
            wrist, rig["pos"][:, bones.index("handbody_" + suffix)], atol=1e-6, rtol=0
        ):
            raise ValueError(f"{side} wrist is inconsistent with the named hand anchor")
        for i, axis_name in enumerate("xyz"):
            out[f"{side}_wrist_{axis_name}_m"] = wrist[:, i]
        step = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
        out[f"{side}_wrist_step_m"] = np.r_[step, np.nan]
        out[f"{side}_wrist_speed_m_s"] = np.r_[step / np.diff(t), np.nan]
    return pd.DataFrame(out)


def segments(meta, timestamps):
    """Assign each source time to one ordered half-open metadata interval."""
    events = meta.get("segments") or [
        {
            "task": meta["task"],
            "kind": "trial",
            "start": 0.0,
            "stop": meta["duration_s"],
        }
    ]
    starts = np.array([s["start"] for s in events], float)
    stops = np.array([s["stop"] for s in events], float)
    if (
        not np.isfinite(starts + stops).all()
        or np.any(stops <= starts)
        or not np.allclose(stops[:-1], starts[1:], atol=1e-8, rtol=0)
        or abs(starts[0]) > 1e-8
        or abs(stops[-1] - meta["duration_s"]) > 1e-8
        or timestamps[0] < starts[0]
        or timestamps[-1] >= stops[-1]
    ):
        raise ValueError("Segments must partition the complete trial")
    return events, np.searchsorted(starts, timestamps, side="right") - 1


def summarize(frames, poses):
    """Count only supported frame estimates, reporting both denominator and coverage."""
    stats = {"pairs": len(frames), "rig_samples": len(poses)}
    for key in REGIONS:
        values = frames[key + "_p75"].dropna().to_numpy()
        stats[key + "_pairs"] = len(values)
        stats[key + "_coverage"] = len(values) / len(frames) if len(frames) else np.nan
        stats[key + "_p75_mean"] = values.mean() if len(values) else np.nan
        stats[key + "_p75_p95"] = np.percentile(values, 95) if len(values) else np.nan

    duration = (
        poses.time_s.iloc[-1] - poses.time_s.iloc[0] if len(poses) > 1 else np.nan
    )
    stats["rig_span_s"] = duration
    for side in SIDES:
        # The outgoing step of the final sample is outside this window.
        steps = poses[f"{side}_wrist_step_m"].iloc[:-1]
        path = steps.sum(min_count=1)
        stats[f"{side}_wrist_path_m"] = path
        stats[f"{side}_wrist_speed_m_s"] = path / duration
        stats[f"{side}_wrist_peak_m_s"] = (
            poses[f"{side}_wrist_speed_m_s"].iloc[:-1].max()
        )
    angle = poses.trunk_flexion_deg
    stats["trunk_flexion_range_deg"] = (
        angle.max() - angle.min() if len(angle) > 1 else np.nan
    )
    return stats


def analyze(folder, root):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta["passed"] is not True:
        raise ValueError("Mechanical audit failed")
    with np.load(folder / "rig.npz", allow_pickle=False) as archive:
        rig = {
            k: archive[k]
            for k in ("times", "fps", "bones", "site_names", "sites", "pos", "movement")
        }
    pose = kinematics(rig)
    labels = owner_labels(rig)
    with np.load(folder / "reference.npz", allow_pickle=False) as a:
        times = a["times"]
        if (
            int(rig["fps"]) != 24
            or meta.get("measurement_hz", 12) != 12
            or len(times) != len(a["ids"])
            or times.shape != rig["times"][::2].shape
            or not np.allclose(times, rig["times"][::2], atol=1e-7, rtol=0)
        ):
            raise ValueError("Expected the 12 Hz reference sampled from the 24 Hz rig")
        frames = surface_stats(a["ids"], a["flow"], a["valid"], labels)
    events, idx = segments(meta, rig["times"])
    frames.insert(0, "time_s", times[:-1])
    frames.insert(1, "end_time_s", times[1:])
    frames.insert(0, "pair", np.arange(len(frames)))
    pose.insert(0, "sample", np.arange(len(pose)))
    case = {
        "case": folder.relative_to(root).as_posix(),
        **{k: meta[k] for k in ("task", "seed", "family", "posture")},
    }
    for table, indices in [(frames, idx[::2][:-1]), (pose, idx)]:
        table.insert(0, "segment_task", [events[i]["task"] for i in indices])
        table.insert(0, "segment", indices)
        for key, val in reversed(case.items()):
            table.insert(0, key, val)
    clip = {**case, **summarize(frames, pose)}
    windows = []
    for i, segment in enumerate(events):
        start, stop = segment["start"], segment["stop"]
        # Keep a displacement ending exactly on the boundary. Never include a step across it.
        sub = frames[(frames.segment == i) & (frames.end_time_s <= stop)]
        sample = pose[(pose.time_s >= start) & (pose.time_s <= stop)]
        windows.append(
            {
                **case,
                "segment": i,
                "segment_task": segment["task"],
                "kind": segment.get("kind", "trial"),
                "start_s": start,
                "stop_s": stop,
                **summarize(sub, sample),
            }
        )
    return frames, pose, clip, windows


def run(root, out):
    root, out = Path(root), Path(out)
    folders = sorted(
        {
            p.parent
            for name in ("metadata.json", "reference.npz")
            for p in root.rglob(name)
        }
    )
    if not folders:
        raise ValueError("No trial exports found")
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    frames, poses, clips, windows, failed = [], [], [], [], []
    for folder in folders:
        try:
            a, b, c, d = analyze(folder, root)
        except (
            OSError,
            ValueError,
            TypeError,
            LookupError,
            ArithmeticError,
            EOFError,
            BadZipFile,
        ) as exc:
            failed.append(
                {
                    "case": folder.relative_to(root).as_posix(),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        frames.append(a)
        poses.append(b)
        clips.append(c)
        windows.extend(d)
    tables = {"failures": pd.DataFrame(failed, columns=["case", "reason"])}
    if clips:
        tables.update(
            frames=pd.concat(frames, ignore_index=True),
            kinematics=pd.concat(poses, ignore_index=True),
            clips=pd.DataFrame(clips),
            segments=pd.DataFrame(windows),
        )
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    print(
        f"{len(clips)} clips, {len(windows)} segments, {len(failed)} failed exports. Results in {out}"
    )
    return len(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    try:
        return int(run(args.root, args.output) > 0)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
