"""Pixel-centre, pinhole-free orthographic projection; RGB and geometry share a scene."""

import numpy as np


def build_scene(c, m):
    p = m["part_pos"].copy()
    r = m["part_rot"].copy()
    names = list(m["part_names"])
    box = list(m["box"])
    sizes = list(m["size"])
    colors = list(m["color"])
    people = list(m["person"])
    shifts = []
    rots = []

    def add(n, mid, wh, b, col):
        names.append(n)
        box.append(b)
        sizes.append(wh)
        colors.append(col)
        people.append(False)
        shifts.append(mid)
        rots.append(np.eye(3))

    if c.room == "living_room":
        add("sofa", (1.05, 0.27, -0.8), (0.59, 0.22, 0.29), True, (0.58, 0.36, 0.25))
        add(
            "sofa_back",
            (1.05, 0.59, -1.03),
            (0.59, 0.15, 0.07),
            True,
            (0.67, 0.49, 0.34),
        )
        add(
            "wall_art",
            (-0.75, 1.02, -1.25),
            (0.31, 0.21, 0.03),
            True,
            (0.69, 0.67, 0.41),
        )
    if c.room == "classroom":
        add("board", (-0.38, 1.02, -1.3), (0.75, 0.27, 0.025), True, (0.18, 0.37, 0.31))
        for i, x in enumerate((-0.73, 0.82)):
            add(
                "desk" + str(i),
                (x, 0.49, -0.58),
                (0.27, 0.035, 0.2),
                True,
                (0.67, 0.49, 0.34),
            )
            add(
                "desk_leg" + str(i),
                (x, 0.23, -0.58),
                (0.035, 0.24, 0.035),
                True,
                (0.39, 0.37, 0.32),
            )
    if c.other_person:
        for ix in np.flatnonzero(m["person"]):
            add(
                "other_" + str(m["part_names"][ix]),
                m["part_pos"][0, ix] + [0.65, 0, -0.26],
                m["size"][ix],
                False,
                (0.51, 0.34, 0.48),
            )
            rots[-1] = m["part_rot"][0, ix]
    if c.occluder:
        add(
            "foreground_panel",
            (0.18, 0.53, 0.42),
            (0.11, 0.22, 0.045),
            True,
            (0.56, 0.41, 0.30),
        )
    if shifts:
        p = np.concatenate(
            [p, np.broadcast_to(shifts, (len(p), len(shifts), 3))], axis=1
        )
        r = np.concatenate(
            [r, np.broadcast_to(rots, (len(r), len(rots), 3, 3))], axis=1
        )
    ang = np.deg2rad(c.view)
    tilt = np.deg2rad(8)
    back = np.array(
        [np.sin(ang) * np.cos(tilt), np.sin(tilt), np.cos(ang) * np.cos(tilt)]
    )
    right = np.array([np.cos(ang), 0, -np.sin(ang)])
    up = np.cross(back, right)
    basis = np.array([right, up, back])
    center = np.array([0, 0.76 * c.scale, 0])
    span = max(2.04, 1.79 * c.width / c.height) * c.scale
    color = np.array(colors, dtype=float)
    rng = np.random.default_rng(c.seed)
    color[np.array(people)] *= rng.uniform(0.86, 1.04, (1, 3))
    shift = (
        np.stack(
            [
                np.sin(2 * np.pi * 0.63 * m["t"]),
                0.6 * np.sin(2 * np.pi * 0.89 * m["t"]),
            ],
            axis=-1,
        )
        * c.camera_sway_px
    )
    origins = (
        center
        + back * 4
        + (-shift[:, 0, None] * right + shift[:, 1, None] * up) * span / c.width
    )
    from .appearance import dress

    return dress(
        dict(
            camera_shift_px=shift,
            origins=origins,
            lighting=np.array(c.lighting),
            pos=p,
            rot=r,
            size=np.array(sizes),
            box=np.array(box),
            color=np.clip(color, 0, 1),
            person=np.array(people),
            names=np.array(names),
            basis=basis,
            origin=center + back * 4,
            span=np.array(span),
        ),
        c,
        m,
    )


def project(points, s, w, h):
    rel = (points - s["origin"]) @ s["basis"].T
    return np.stack(
        [
            rel[..., 0] * w / s["span"] + (w - 1) / 2,
            (h - 1) / 2 - rel[..., 1] * w / s["span"],
        ],
        axis=-1,
    ), -rel[..., 2]


def rays(s, w, h):
    y, x = np.mgrid[:h, :w]
    return (
        s["origin"]
        + ((x - (w - 1) / 2) * s["span"] / w)[..., None] * s["basis"][0]
        - ((y - (h - 1) / 2) * s["span"] / w)[..., None] * s["basis"][1]
    )


def raster(s, i, w, h):
    s = dict(s, origin=s["origins"][i]) if "origins" in s else s
    start = rays(s, w, h)
    d = -s["basis"][2]
    depth = np.full((h, w), np.inf)
    ids = np.full((h, w), -1, np.int16)
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:] = [205, 214, 211]
    for j, (p, R, rad, box, color) in enumerate(
        zip(s["pos"][i], s["rot"][i], s["size"], s["box"], s["color"])
    ):
        uv, _ = project(p, s, w, h)
        rr = np.linalg.norm(rad) * w / s["span"] + 2
        x0, y0 = np.maximum(0, np.floor(uv - rr)).astype(int)
        x1, y1 = np.minimum((w, h), np.ceil(uv + rr)).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        sl = np.s_[y0:y1, x0:x1]
        o = (start[sl] - p) @ R
        v = d @ R
        if box:
            parallel = np.abs(v) < 1e-10
            rd = np.where(parallel, 1.0, v)
            a = (-rad - o) / rd
            b = (rad - o) / rd
            enter = np.where(parallel, -np.inf, np.minimum(a, b)).max(-1)
            leave = np.where(parallel, np.inf, np.maximum(a, b)).min(-1)
            hit = (leave >= enter) & ~((np.abs(o) > rad) & parallel).any(-1)
            t = enter
        else:
            ov = o / rad
            dv = v / rad
            dv2 = dv @ dv
            b = ov @ dv
            disc = b * b - dv2 * ((ov * ov).sum(-1) - 1)
            hit = disc >= 0
            t = (-b - np.sqrt(np.maximum(disc, 0))) / dv2
        keep = hit & (t > 0) & (t < depth[sl])
        if not keep.any():
            continue
        dep = depth[sl]
        dep[keep] = t[keep]
        ids[sl][keep] = j
        local = o[keep] + t[keep, None] * v
        if box:
            axis = np.argmax(np.abs(local / rad), axis=-1)
            normal = np.zeros_like(local)
            normal[np.arange(len(local)), axis] = np.sign(
                local[np.arange(len(local)), axis]
            )
        else:
            normal = local / rad**2
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        shading = 0.73 + 0.27 * np.clip(
            (normal @ R.T) @ np.array([-0.4, 0.65, 0.65]), -1, 1
        )
        texture = 0.95 + 0.05 * np.cos(local[:, 0] * 90) * np.cos(local[:, 1] * 65)
        rgb[sl][keep] = np.uint8(
            255 * np.clip(color * shading[:, None] * texture[:, None], 0, 1)
        )
    return rgb, ids, depth.astype("float32")


def relight(rgb, c, t):
    if c.lighting == "steady":
        return rgb
    if c.lighting == "flicker":
        factor = 0.78 + 0.2 * np.cos(2 * np.pi * 0.8 * t)
    else:
        x = np.linspace(-1, 1, rgb.shape[1])
        factor = (
            1
            - 0.45 * np.exp(-(((x - 0.65 * np.sin(2 * np.pi * 0.75 * t)) / 0.22) ** 2))
        )[None, :, None]
    return np.uint8(np.clip(rgb.astype(float) * factor, 0, 255))


def correspondence(s, i, ids, depth, next_ids, next_depth):
    h, w = ids.shape
    y, x = np.indices((h, w))
    flow = np.zeros((h, w, 2), np.float32)
    valid = np.zeros((h, w), bool)
    current = dict(s, origin=s["origins"][i]) if "origins" in s else s
    nxt = dict(s, origin=s["origins"][i + 1]) if "origins" in s else s
    good = ids >= 0
    j = ids[good]
    world = rays(current, w, h)[good] - depth[good, None] * s["basis"][2]
    local = np.einsum("ni,nij->nj", world - s["pos"][i, j], s["rot"][i, j])
    future = np.einsum("nij,nj->ni", s["rot"][i + 1, j], local) + s["pos"][i + 1, j]
    uv, z = project(future, nxt, w, h)
    flow[good] = uv - np.stack([x[good], y[good]], axis=1)
    px, py = np.rint(uv).astype(int).T
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px = np.clip(px, 0, w - 1)
    py = np.clip(py, 0, h - 1)
    valid[good] = (
        inside
        & (next_ids[py, px] == j)
        & (np.abs(z - next_depth[py, px]) < 2 * s["span"] / w)
    )
    return flow, valid
