"""Calibrated mesh replay with separate labels for the actor and the props."""

import subprocess
from functools import lru_cache
from itertools import product

import numpy as np

from dynamics_study.scene import draw_scene, view


@lru_cache(None)
def primitive(kind):
    v = []
    faces = []

    def ring(y, r, ny, nr, steps=28):
        ids = []
        for a in 2 * np.pi * np.arange(steps) / steps:
            x, z = np.cos(a), np.sin(a)
            ids.append(len(v))
            v.append([r * x, y, r * z, nr * x, ny, nr * z])
        return ids

    def bridge(a, b):
        for j in range(len(a)):
            faces.extend([[a[j - 1], a[j], b[j]], [b[j], b[j - 1], a[j - 1]]])

    if kind == "cylinder":
        bridge(ring(-1, 1, 0, 1), ring(1, 1, 0, 1))
        for s in [-1, 1]:
            bridge(ring(s, 1, s, 0), ring(s, 0, s, 0))
    elif kind == "sphere":
        prev = None
        for theta in np.linspace(-np.pi / 2, np.pi / 2, 15):
            p, q = np.sin(theta), np.cos(theta)
            ids = ring(p, q, p, q)
            if prev is not None:
                bridge(prev, ids)
            prev = ids
    elif kind == "box":
        for i, s in product(range(3), [-1, 1]):
            normal = np.eye(3)[i] * s
            j = len(v)
            for a, b in [(-1, -1), (-1, 1), (1, 1), (1, -1)]:
                v.append([*np.roll([s, a, b], i), *normal])
            faces.extend([[j, j + 1, j + 2], [j, j + 2, j + 3]])
    else:
        raise ValueError(kind)
    return np.array(v), np.array(faces, "i")


def camera(V, M, angle, w, seat):
    """Fit a single camera to all segment bounds without tracking the subject."""
    theta = np.deg2rad(angle)
    back = np.array([np.sin(theta), 0.26 if seat else 0.15, np.cos(theta)])
    back /= np.linalg.norm(back)
    right = np.cross([0, 1, 0], back)
    right /= np.linalg.norm(right)
    axes = np.array([right, np.cross(right, back), -back])
    corners = np.array(list(product((-1, 1), repeat=3)))
    low = []
    high = []
    near = []
    slope = 0.445 * 36 / 53
    for b in range(1, M.shape[1]):
        nodes = V[V[:, 6] == b, :3]
        if not len(nodes):
            continue
        a, z = nodes.min(0), nodes.max(0)
        local = (a + z + (z - a) * corners) * 0.5
        world = local @ M[:, b, :3, :3].transpose(0, 2, 1) + M[:, b, None, :3, 3]
        xyz = world.reshape(-1, 3) @ axes.T
        xy, depth = xyz[:, :2], xyz[:, 2:]
        low.append((xy + slope * depth).min(0))
        high.append((xy - slope * depth).max(0))
        near.append(-depth.min())
    lo, hi = np.min(low, axis=0), np.max(high, axis=0)
    dist = float(max((hi - lo).max() / (2 * slope), max(near) + 0.4))
    center = axes.T @ np.r_[(lo + hi) / 2, -dist]
    E = np.eye(4)
    E[:3, :3] = axes
    E[:3, 3] = -axes @ center
    K = np.eye(4)
    K[0, 0] = K[1, 1] = w * 53 / 36
    K[:2, 2] = (w - 1) / 2
    return K @ E, E


def layout(rig, appearance, yaw, width):
    seat = str(rig["movement"]) == "rock"
    # Extract the original segment transforms using the world matrix at ID 0.
    v, stat, dyn, c, projected, params = view(
        dict(rig, movement="rock" if seat else "flap"), appearance, width, yaw
    )
    local = np.linalg.solve(projected[:, 0:1], projected)
    _, offset = local.shape[:2]
    vertices = [v]
    colors = [c]
    tris = [dyn]
    nv = len(v)
    if offset + len(rig["prop_size"]) > 256:
        raise ValueError("Too many prop parts")
    for k, (kind, size, rgb) in enumerate(
        zip(rig["prop_kind"], rig["prop_size"], rig["prop_rgb"])
    ):
        pts, tri = primitive(str(kind))
        norms = pts[:, 3:6] / size
        norms /= np.linalg.norm(norms, axis=1, keepdims=True)
        vertices.append(
            np.c_[
                pts[:, :3] * size,
                norms,
                np.full(len(pts), offset + k),
                np.zeros(len(pts)),
            ]
        )
        colors.append(np.broadcast_to(rgb[::-1], (len(pts), 3)))
        tris.append(nv + tri)
        nv += len(pts)
    M = np.concatenate([local, rig["prop_pose"].transpose(1, 0, 2, 3)], axis=1)
    V = np.ascontiguousarray(np.vstack(vertices), dtype="f")
    P, E = camera(V, M, yaw, width, seat)
    params.pop("distance")
    params.update(
        camera_xyz=(-E[:3, :3].T @ E[:3, 3]).tolist(),
        world_to_camera=E.tolist(),
        focal_ratio=53 / 36,
        principal_point="image center",
        first_prop_id=offset,
        appearance=appearance,
    )
    return (
        V,
        stat,
        np.ascontiguousarray(np.vstack(tris), "i"),
        np.ascontiguousarray(np.vstack(colors), "f"),
        P @ M,
        params,
    )


def reference(rig, appearance, yaw):
    # Compute framing from the full motion before decimation.
    V, st, dy, C, M, meta = layout(rig, appearance, yaw, 480)
    frames, owners, flow, valid, _ = draw_scene(
        (V, st, dy, C, M[::2].copy(), meta), 160, 3
    )
    offset = meta["first_prop_id"]
    props = owners >= offset
    body = np.where(props, 0, owners).astype("uint8")
    objects = np.where(props, owners.astype(int) - offset + 1, 0).astype("uint8")
    valid[body[:-1] == 0] = 0
    flow[body[:-1] == 0] = 0
    info = {
        "clean": frames,
        "ids": body,
        "prop_ids": objects,
        "flow": flow,
        "valid": valid,
        "times": rig["times"][::2],
        "mask": (body > 0).astype("uint8"),
    }
    return info, meta


def preview(rig, appearance, yaw, size=432):
    scene = layout(rig, appearance, yaw, size)
    return draw_scene(scene, size, 1, color_only=True)[0]


def movie(path, frames, fps):
    h, w = frames.shape[1:3]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "1",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for frame in frames:
            p.stdin.write(frame.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("FFmpeg could not encode the movie")
