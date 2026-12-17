"""Features requiring only six pose landmarks and three total-flow summaries."""

from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np, pandas as pd, json, cv2, time, argparse
from dataclasses import replace
from .bank import settings
from .driver import OPTIONS
from slr.scene import project, build_scene, raster
from prism.optical_flow import OpticalFlowSettings, analyze_optical_flow_arrays
from concurrent.futures import ProcessPoolExecutor

P = [
    "wrist_speed",
    "trunk_speed",
    "arm_residual",
    "trunk_residual",
    "arm_asymmetry",
    "coordination",
]
F = ["flow_level", "spatial_tail", "temporal_tail"]
keys = [
    "pixel_p75_body_heights_per_sec_median",
    "pixel_p90_body_heights_per_sec_median",
    "pixel_p75_body_heights_per_sec_temporal_p90",
]
fields = ["optical_flow_" + k for k in keys]


def flow_stats(x):
    a, b, c = x
    return dict(zip(F, [np.log(a), np.log(b / a), np.log(c / a)]))


grid = np.arange(9) / 4


def harmonic_bases():
    w = np.linspace(0.45, 1.85, 29) * 2 * np.pi
    return np.array(
        [
            np.linalg.qr(
                np.stack(
                    [np.ones_like(grid), np.sin(f * grid), np.cos(f * grid)], axis=1
                )
            )[0]
            for f in w
        ]
    )


B = harmonic_bases()


def residual(a):
    x = a.reshape(len(a), -1)
    x = x - x.mean(0)
    explained = np.square(B.transpose(0, 2, 1) @ x).sum((1, 2)).max()
    return np.sqrt(
        np.clip((np.sum(x * x) - explained) / (np.sum(x * x) + 1.0e-6), 0.0, 1.0)
    )


def pose_stats(x, t, height):
    # Interpolate onto a common 2-second, 4 Hz grid. Same camera-space convention in both groups.
    assert t[0] <= 1.0e-8 and t[-1] >= 2 - 1.0e-8 and height > 0
    p = (
        np.stack(
            [np.interp(grid, t, a) for a in x.reshape(len(t), -1).T], axis=1
        ).reshape(9, 6, 2)
        / height
    )
    a = p[:, 2:] - np.tile(p[:, :2], (1, 2, 1))
    trunk = p[:, :2].mean(1)
    v = np.diff(a[:, 2:], axis=0) * 4
    u = np.diff(trunk, axis=0) * 4
    speed = np.linalg.norm(v, axis=2)
    m = speed.mean(0)
    x0, x1 = speed.T
    coord = np.sum((x0 - x0.mean()) * (x1 - x1.mean())) / np.sqrt(
        (np.sum((x0 - x0.mean()) ** 2) + 0.0001)
        * (np.sum((x1 - x1.mean()) ** 2) + 0.0001)
    )
    return dict(
        zip(
            P,
            [
                np.log(0.01 + speed.mean()),
                np.log(0.01 + np.linalg.norm(u, axis=1).mean()),
                residual(a),
                residual(trunk),
                abs(m[0] - m[1]) / (m.sum() + 0.01),
                coord,
            ],
        )
    )


def real(root, threshold=0.5, extra=None, behaviors=("flap", "rock"), minimum=10):
    d = pd.read_csv(root / "prism_pose_merged(4).csv")
    assert d.episode_id.is_unique
    rows = []
    with ZipFile(root / "pose_tracks.zip") as z:
        for r in d.itertuples():
            if r.behavior not in behaviors or not (
                r.pose_valid_pair_count >= 3 and r.pose_valid_pair_fraction >= 0.5
            ):
                continue
            h = r.pose_median_mask_height_px
            f = np.array([getattr(r, k) for k in fields])
            if not np.all((f > 0) & np.isfinite(f)) or not np.isfinite(h) or h <= 0:
                continue
            with np.load(BytesIO(z.read("pose_tracks/" + r.episode_id + ".npz"))) as a:
                sl = slice(
                    int(r.core_start_frame - r.analysis_start_frame),
                    int(r.core_end_frame - r.analysis_start_frame),
                )
                x = a["xy"][sl, 5:11, :].astype(float)
                v = a["confidence"][sl, 5:11]
            ok = (
                np.isfinite(x).all((1, 2))
                & (v >= threshold).all(1)
                & (np.linalg.norm(x[:, 2:] - x[:, :4], axis=2) > 1).all(1)
            )
            n = int(np.ceil(2 * r.fps)) + 1
            if len(ok) < n:
                continue
            intervals = np.flatnonzero(np.convolve(ok, np.ones(n), "valid") == n)
            if not len(intervals):
                continue
            i = intervals[0]
            rows.append(
                dict(
                    task=r.behavior,
                    pid=r.participant_id,
                    **pose_stats(x[i : i + n], np.arange(n) / r.fps, h),
                    **(
                        extra(x[i : i + n], np.arange(n) / r.fps, h)
                        if extra is not None
                        else {}
                    ),
                    **flow_stats(f),
                )
            )
    df = pd.DataFrame(rows)
    return df[df.groupby(["task", "pid"]).pid.transform("size") >= minimum].copy()


def sim(p, override=None, extra=None):
    cv2.setNumThreads(1)
    with np.load(p) as z:
        m = dict(z)
    meta = json.loads(str(m.pop("meta")))
    if not meta["accepted"]:
        return [meta]
    label, seed = meta["label"], meta["seed"]
    c, _ = settings(label, seed)
    if override is not None:
        c = replace(override, width=184, height=164)
    t = m["t"]
    rows = []
    indices = [
        list(m["joint_names"]).index(k + "_" + side)
        for k in ["shoulder", "elbow", "wrist"]
        for side in ("l", "r")
    ]
    for view in [0, 40, 75]:
        s = build_scene(replace(c, view=view), m)
        uv, _ = project(m["joint_positions"][:, indices], s, c.width, c.height)
        frames, ids, _ = map(
            np.asarray, zip(*(raster(s, j, c.width, c.height) for j in range(len(t))))
        )
        mask = (ids >= 0) & s["person"][ids]
        h = np.median(mask.any(2).sum(1))
        f = analyze_optical_flow_arrays(
            np.ascontiguousarray(frames[..., ::-1]),
            mask,
            t,
            settings=OpticalFlowSettings(
                camera_correction="none",
                region_mode="source",
                forward_backward_check=False,
                minimum_valid_pixels=25,
                torso_minimum_pixels=12,
            ),
        )["measurements"]
        vals = np.array([f.get(col, np.nan) for col in fields], float)
        if not np.all((vals > 0) & np.isfinite(vals)):
            raise ValueError("Invalid flow field")
        rows.append(
            dict(
                **meta,
                view=view,
                **pose_stats(uv[3:14], t[3:14] - t[3], h),
                **(extra(uv[3:14], t[3:14] - t[3], h) if extra is not None else {}),
                **flow_stats(vals),
            )
        )
    return rows


def worker(p):
    output = p.with_suffix(".json")
    if not output.exists():
        output.write_text(json.dumps(sim(p), allow_nan=False))
    return json.loads(output.read_text())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("tmp", type=Path)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--wait", action="store_true")
    args = a.parse_args()
    files = [
        args.tmp / f"{k}-{i}-{s}.npz"
        for i in range(18)
        for k in ("flap", "rock")
        for s in OPTIONS
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for j in range(0, len(files), 18):
            batch = files[j : j + 18]
            if args.wait:
                while not all(p.exists() for p in batch):
                    time.sleep(2)
                time.sleep(0.25)
            for group in pool.map(worker, batch):
                rows.extend(group)
            print(len(rows), "rows", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv("results/synthetic_features.csv", index=False)
