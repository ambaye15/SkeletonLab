import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .motion import run_motion
from .scene import build_scene, correspondence, project, raster, relight


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_clip(c, out, renderer="fast", reference=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if renderer not in ("fast", "blender"):
        raise ValueError("Unknown renderer")
    m = run_motion(c, reference)
    s = build_scene(c, m)
    w, h = c.width, c.height
    c.save(out / "scenario.json")
    np.savez_compressed(out / "physics.npz", **m)
    np.savez_compressed(out / "scene.npz", **s)
    frames = []
    labels = []
    depths = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if renderer == "blender":
            exe = shutil.which("blender")
            if not exe:
                raise RuntimeError("Install Blender and put blender on PATH")
            cmd = [
                exe,
                "-b",
                "-t",
                "2",
                "--python-exit-code",
                "1",
                "-P",
                str(Path(__file__).with_name("blender_job.py")),
                "--",
                str((out / "scene.npz").resolve()),
                td,
                str(w),
                str(h),
                str(c.fps),
            ]
            with (out / "blender.log").open("w") as f:
                subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
        for i, t in enumerate(m["t"]):
            if renderer == "blender":
                rgb = cv2.cvtColor(
                    cv2.imread(str(tmp / f"{i:05d}.png")), cv2.COLOR_BGR2RGB
                )
                with np.load(tmp / f"{i:05d}.npz") as g:
                    ids = g["ids"]
                    z = g["depth"]
            else:
                rgb, ids, z = raster(s, i, w, h)
            frames.append(
                rgb
                if renderer == "blender" and c.lighting == "moving_shadow"
                else relight(rgb, c, t)
            )
            labels.append(ids)
            depths.append(z)
    ids = np.array(labels)
    depth = np.array(depths)
    mask = (ids >= 0) & s["person"][np.maximum(ids, 0)]
    uv, jdepth = project(m["joint_positions"], s, w, h)
    uv += s["camera_shift_px"][:, None, :]
    px, py = np.rint(uv).astype(int).transpose(2, 0, 1)
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    ix = np.arange(len(ids))[:, None]
    px = np.clip(px, 0, w - 1)
    py = np.clip(py, 0, h - 1)
    seen = (
        inside & mask[ix, py, px] & (abs(depth[ix, py, px] - jdepth) < 0.14 * c.scale)
    )
    ff, vv = zip(
        *(
            correspondence(s, i, ids[i], depth[i], ids[i + 1], depth[i + 1])
            for i in range(len(ids) - 1)
        )
    )
    rgb = np.array(frames)
    np.savez_compressed(
        out / "observations.npz",
        rgb=rgb,
        mask=mask,
        instance_ids=ids,
        depth_m=depth,
        flow_px=np.array(ff),
        flow_visible=np.array(vv),
        joint_uv=uv,
        joint_visible_approx=seen,
        t=m["t"],
    )
    writer = cv2.VideoWriter(
        str(out / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), c.fps, (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    for fr in rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    truth = motion_truth(c, m, renderer)
    dump(out / "truth.json", truth)
    return out


def motion_truth(c, m, renderer):
    # Command intervals are half-open and can occur in more than one drive.
    intervals = sorted({tuple(a) for a in m["intervals"]})
    from .targets import PRIMARY

    active = PRIMARY[c.movement]
    idx = list(m["dof_names"]).index(active)
    from scipy.signal import find_peaks

    keep = np.zeros(len(m["t"]), bool)
    for a, b in intervals:
        keep |= (m["t"] >= a) & (m["t"] < b)
    peaks, _ = find_peaks(
        m["q"][:, idx], prominence=np.deg2rad(2), distance=max(1, int(c.fps * 0.14))
    )
    peaks = peaks[keep[peaks]]
    gaps = [
        np.diff(m["t"][peaks][(m["t"][peaks] >= a) & (m["t"][peaks] < b)])
        for a, b in intervals
    ]
    periods = np.concatenate(gaps) if gaps else np.array([])
    rate = float(1 / np.median(periods)) if len(periods) >= 2 else None
    from scipy.ndimage import uniform_filter1d

    energy = uniform_filter1d(
        m["qd"][:, idx] ** 2, size=max(1, round(0.35 * c.fps)), mode="nearest"
    )
    active_mask = energy > np.deg2rad(8) ** 2
    edges = np.flatnonzero(
        np.diff(np.r_[False, active_mask, False].astype(int))
    ).reshape(-1, 2)
    observed = [[float(a / c.fps), float(b / c.fps)] for a, b in edges]
    return dict(
        mechanical_intervals=observed,
        mechanical_interval_basis="primary joint speed RMS in centered 0.35 s window > 8 deg/s; descriptive convention",
        posture=str(m["posture"]),
        activity=c.movement,
        environment=c.room,
        other_people_present=c.other_person or c.passer,
        occluder_present=c.occluder or c.passer,
        lighting=c.lighting,
        intervals=intervals,
        interval_basis="command gate, not mechanical onset",
        renderer=renderer,
        physical_reference=dict(
            dof=active,
            peak_rate_hz=rate,
            peak_times_sec=m["t"][peaks].tolist(),
            tracking_rmse_rad=float(
                np.mean((m["q_target"][:, idx] - m["q"][:, idx]) ** 2) ** 0.5
            ),
            actual_excursion_deg=float(np.rad2deg(np.ptp(m["q"][:, idx]))),
            com_excursion_m=np.ptp(m["com"], axis=0).tolist(),
            mean_seat_normal_force_N=float(m["seat_force"].mean())
            if c.backend == "mujoco"
            else None,
        ),
    )


def write_views(c, out, angles, renderer):
    from dataclasses import replace
    from hashlib import sha256

    root = Path(out)
    if not angles or len(set(angles)) != len(angles):
        raise ValueError("Use distinct view angles")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose a fresh output directory")
    records = []
    signature = None
    for i, angle in enumerate(angles):
        folder = write_clip(replace(c, view=angle), root / f"camera_{i:02d}", renderer)
        with np.load(folder / "physics.npz") as data:
            digest = sha256(
                b"".join(data[k].tobytes() for k in ("t", "q", "joint_positions"))
            ).hexdigest()
        if signature not in (None, digest):
            raise RuntimeError("Camera views have different physical trajectories")
        signature = digest
        records.append(dict(angle_deg=angle, path=folder.name))
    result = dict(physics_sha256=signature, views=records)
    dump(root / "views.json", result)
    return result
