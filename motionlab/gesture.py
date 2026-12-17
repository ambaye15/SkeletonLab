"""Two research gestures for the muscle controller. The clap gesture models approach and separation only."""

from pathlib import Path
import argparse, json, numpy as np, cv2
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from noise.driver import smooth_random
from noise.bank import observed
from skeleton.simulate import Robot, preset, examine
from slr.targets import target
from slr.scene import build_scene, raster, project
from .observe import observe

MODES = ["periodic", "separate", "shared", "strong"]


def drive(c, names, h, style, draw):
    _, action, mode = style.split("_")
    rng = np.random.default_rng(draw)
    t, q = target(replace(c, variation=0.0), names, h)
    g = dict(periodic=0.0, separate=1.0, shared=1.0, strong=1.75)[mode]
    rho = 0 if mode == "separate" else 0.82
    theta = rng.uniform(0, 2 * np.pi)

    def process(tau):
        z = smooth_random(t, tau, rng, (3,))
        return np.tanh(np.sqrt(rho) * z[:, 0, None] + np.sqrt(1 - rho) * z[:, 1:])

    warp = process(0.45)
    excursion = process(0.54)
    drift = process(0.37)
    gate = 0.5 - 0.5 * np.cos(
        np.pi * np.clip((np.minimum(t, c.seconds - t) - 0.16) / 0.87, 0, 1)
    )
    # Integrate changing speed from the centre of the observation window.
    phase = np.cumsum(0.16 * g * warp, 0) / c.fps
    p = 2 * np.pi * c.rate * (t[:, None] + phase - phase[len(t) // 2]) + theta
    z = np.sin(p) * (1 + 0.16 * g * excursion)

    def put(name, x):
        q[:, names.index(name)] = np.deg2rad(x)

    put("spine.yaw", g * 3 * gate * drift.mean(1))
    put("spine.roll", g * 2 * gate * warp.mean(1))
    for i, side in enumerate(["l", "r"]):
        u = z[:, i]
        d = g * drift[:, i]
        if action == "wave":
            abd = np.clip(86 + 1.3 * c.amplitude * u + 3 * d, 18, 146)
            sh = 10 + 4 * d
            el = 21 + 6 * u + 4 * d
        else:
            abd = np.clip(16 + 1.3 * c.amplitude * u + 2 * d, -31, 70)
            sh = 20 - 7 * u + 2 * d
            el = 50 - 9 * u + 3 * d
        put("shoulder_" + side + ".abduction", 20 + gate * (abd - 20))
        put("shoulder_" + side + ".flexion", 15 + gate * (sh - 15))
        put("elbow_" + side + ".flexion", 32 + gate * (el - 32))
        put("wrist_" + side + ".flexion", gate * (5 * np.sin(p[:, i] - 0.35) + 4 * d))
    return t, q


def setting(action, mode, seed):
    rng = np.random.default_rng(9751 + seed)
    wave = action == "wave"
    rate = rng.uniform(0.45, 0.81) if wave else rng.uniform(0.62, 1.17)
    amp = rng.uniform(44, 57) if wave else rng.uniform(39, 47)
    c = replace(
        preset("flap"),
        fps=36,
        width=160,
        height=120,
        view=float(rng.uniform(-15, 15)),
        rate=float(rate),
        amplitude=float(amp / 1.3),
        arms=float(rng.uniform(0.94, 1.06)),
        seed=91 + seed,
    )
    return c, "kth_" + action + "_" + mode, 19861 + seed


def run(a, k, mode):
    c, style, draw = setting(a, mode, k)
    r = Robot(c, "muscle", adaptive=True, style=style, draw=draw)
    x = r.run()
    info = examine(r, x)
    valid = info["completed"] and info["support"] >= 0.99 and info["rms_deg"] <= 5.0
    info.update(
        action=a,
        mode=mode,
        seed=k,
        accepted=valid,
        rate=c.rate,
        amplitude=1.3 * c.amplitude,
    )
    return c, r, x, info


def render(c, r, x):
    m = {
        k: np.asarray(v)
        for k, v in observed(
            r.m, x, np.rint(np.linspace(1.5, 3.5, 25) * 500).astype(int)
        ).items()
    }
    scene = build_scene(c, m)
    ids = [
        list(m["joint_names"]).index(j + "_" + side)
        for j in ["shoulder", "elbow", "wrist"]
        for side in ("l", "r")
    ]
    uv, _ = project(m["joint_positions"][:, ids], scene, c.width, c.height)
    frames, labels, _ = map(
        np.asarray, zip(*(raster(scene, j, c.width, c.height) for j in range(25)))
    )
    mask = (labels >= 0) & scene["person"][labels]
    gray = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    rgb = np.repeat(gray[..., None], 3, axis=3)
    return rgb, uv, mask


def worker(item):
    a, k, mode, root = item
    f = root / f"{a}_{k:02d}_{mode}.npz"
    if f.exists():
        return
    c, r, x, s = run(a, k, mode)
    extra = {}
    if s["accepted"]:
        rgb, uv, mask = render(c, r, x)
        check, features = observe(rgb, np.dstack([uv, np.ones(uv.shape[:2])]), mask)
        extra.update(rgb=rgb, uv=uv, mask=mask, **features)
    np.savez_compressed(f, meta=json.dumps(s), **extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--seeds", type=int, default=20)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for j, _ in enumerate(
            pool.map(
                worker,
                [
                    (a, k, m, args.out)
                    for k in range(args.seeds)
                    for a in ["wave", "clap"]
                    for m in MODES
                ],
            )
        ):
            if j % 8 == 7:
                print(j + 1, flush=True)
