"""Offline replay with a z buffer and calibrated projection. No display or GPU needed."""

import cv2 as cv, numpy as np, ctypes as ct, os, subprocess, tempfile
from pathlib import Path
from functools import lru_cache
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent


@lru_cache(None)
def binary():
    with tempfile.TemporaryDirectory() as d:
        f = d + "/graphics.so"
        subprocess.check_call(
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "render.cpp"),
                "-o",
                f,
            ]
        )
        lib = ct.CDLL(f)
    for fun, n, m in [(lib.draw, 3, 7), (lib.project, 2, 7)]:
        fun.argtypes = [ct.c_int] * n + [ct.c_void_p] * m
        fun.restype = None
    return lib


@lru_cache(None)
def geometry(seat):
    return dict(np.load(HERE / "assets" / ("sit.npz" if seat else "stand.npz")))


def view(rig, i, w, angle=None):
    g = np.random.default_rng(30000 + i)
    seat = str(rig["movement"]) != "flap"
    scene = geometry(seat)
    V = scene["vertices"]
    T = scene["triangles"]
    mat = scene["materials"].tolist()
    C = scene["colors"].copy()
    cloth = g.choice(
        [
            [0.023, 0.225, 0.208],
            [0.12, 0.185, 0.465],
            [0.42, 0.105, 0.05],
            [0.31, 0.25, 0.11],
            [0.22, 0.086, 0.24],
            [0.05, 0.084, 0.105],
        ]
    )
    C[1] = cloth
    C[2] = cloth * 0.58
    C[mat.index("skin")] = g.choice(
        [
            [0.52, 0.245, 0.145],
            [0.31, 0.12, 0.06],
            [0.785, 0.51, 0.35],
            [0.145, 0.056, 0.028],
        ]
    )
    C[mat.index("plaster")] *= g.uniform(0.64, 1.14, 3)
    C[0] *= g.uniform(0.65, 2, 3)
    colors = (
        255
        * np.power(C[V[:, 7].astype(int), ::-1], 0.455)
        * g.uniform(0.91, 1.09, (1, 3))
    )
    colors *= 1 + g.normal(0, 0.055, (len(colors), 1))
    yaw = g.uniform(-52, 52)
    if angle is not None:
        yaw = float(angle)
    theta = np.deg2rad(yaw)
    dist = g.uniform(2.08, 2.5)
    center = np.array(
        [
            g.uniform(-0.08, 0.08),
            (0.766 if seat else 0.93) + g.uniform(-0.05, 0.05),
            0.085,
        ]
    )
    back = np.array([np.sin(theta), g.uniform(0.015, 0.2), np.cos(theta)])
    back /= np.linalg.norm(back)
    right = np.cross([0, 1, 0], back)
    right /= np.linalg.norm(right)
    extr = np.eye(4)
    extr[:3, :3] = np.stack([right, np.cross(right, back), -back])
    extr[:3, 3] = -extr[:3, :3] @ (center + dist * back)
    K = np.eye(4)
    K[0, 0] = K[1, 1] = w * 53 / 36
    K[:2, 2] = (w - 1) / 2
    proj = K @ extr
    n = len(rig["pos"])
    M = np.tile(np.eye(4), (n, 16 + len(scene["extras"]), 1, 1))
    M[:, :16, :3, 3] = rig["pos"]
    M[:, :16, :3, :3] = rig["rot"]
    M[:, [4, 5, 7, 8], :3, 1] *= rig["arms"]
    M[:, 2, :3, 0] *= rig["breadth"]

    def turn(p, ang):
        m = np.tile(np.eye(4), (n, 1, 1))
        m[:, :3, :3] = Rotation.from_euler("z", ang[:, None]).as_matrix()
        m[:, :3, 3] = p - m[:, :3, :3] @ np.array(p)
        return m

    for j, (b, k, q, z, L, distal) in enumerate(scene["extras"], 16):
        m = M[:, int(b)].copy()
        if k:
            ang = -k * (0.75 + 0.125 * q) * rig["curl"][:, 0 if k == 1 else 1]
            m = m @ turn([0, -0.053, z], ang)
            if distal:
                m = m @ turn([-k * 0.009, -0.052 - L, z - 0.004], ang * 0.75)
        else:
            t = rig["times"]
            m[:, :3, 1] *= (
                1
                - 0.95
                * np.maximum.reduce(
                    [np.exp(-(((t - s) / 0.058) ** 2)) for s in [1.28, 3.85]]
                )
            )[:, None]
        M[:, j] = m
    idx = V[T[:, 0], 6] > 0
    return (
        V,
        T[~idx],
        T[idx],
        np.ascontiguousarray(colors, "f"),
        proj @ M,
        dict(
            yaw=yaw,
            distance=dist,
            shirt=1,
            red=cloth[0],
            green=cloth[1],
            blue=cloth[2],
            skin_red=C[mat.index("skin"), 0],
        ),
    )


def ptr(*args):
    assert all(a.flags.c_contiguous for a in args)
    return [a.ctypes.data for a in args]


def render(rig, i, w=160, s=3, angle=None):
    return draw_scene(view(rig, i, w * s, angle), w, s)


def draw_scene(layout, w, s, *, color_only=False):
    """Render a prepared mesh layout. Object index zero is static scenery."""
    assert s % 2 == 1
    lib = binary()
    W = w * s
    V, stat, dyn, C, M, params = layout
    n = len(M)
    frames = np.empty((n, w, w, 3), np.uint8)
    ids = np.empty((n, w, w), np.uint8)
    pairs = 0 if color_only else n - 1
    uv = np.zeros((pairs, w, w, 2), np.float32)
    vis = np.zeros((pairs, w, w), np.uint8)
    bg = np.full((W, W, 3), 184, np.uint8)
    dz = np.full((W, W), 1.0e5, "f")
    own = np.zeros((W, W), np.uint8)
    # Fill off-set rays with a neutral floor, including the portion outside the stage.
    yy, xx = np.indices((W, W), dtype=np.float32)
    base = (
        np.array([112, 154, 190]) + (yy / W * 16 + 3 * np.sin(yy / 7))[..., None]
    ).astype("uint8")
    bg[yy > W * 0.55] = base[yy > W * 0.55]
    mats = np.ascontiguousarray(M[:, :, :3, :], "f")
    lib.draw(W, len(V), len(stat), *ptr(V, stat, mats[0], C, bg, dz, own))
    if not color_only:
        H = np.ascontiguousarray(M[1:] @ np.linalg.inv(M[:-1]), "f")
    for t, a in enumerate(mats):
        rgb, d, b = bg.copy(), dz.copy(), own.copy()
        lib.draw(W, len(V), len(dyn), *ptr(V, dyn, a, C, rgb, d, b))
        frames[t] = cv.resize(rgb, (w, w), interpolation=cv.INTER_AREA)
        ids[t] = b[s // 2 :: s, s // 2 :: s]
        if t and not color_only:
            lib.project(w, s, *ptr(H[t - 1], pd, pb, d, b, uv[t - 1], vis[t - 1]))
        pd, pb = d, b
    return frames, ids, uv, vis, params
