"""Object-oriented actions for the free-base avatar.

The arm references are derived from Cartesian palm paths with a two-link inverse
kinematics solve. The simulator tracks those references. Props follow the sampled
end effectors, without modifying the simulated poses. Grips, supports, and tools
are visual constraints only. There is no simulated mass, friction or fluid here.
"""

import numpy as np

TASKS = {
    "drink": (
        "Drink from a tumbler",
        "Kitchen",
        "sit",
        "Lift a tumbler, tip the rim for a sip and lower it to the table.",
    ),
    "eat": (
        "Eat with a spoon",
        "Kitchen",
        "sit",
        "Scoop food from a bowl, bring the spoon toward the mouth and return it.",
    ),
    "stir": (
        "Stir a bowl",
        "Kitchen",
        "sit",
        "Move a spoon around the inside of a bowl while the other hand rests nearby.",
    ),
    "pour": (
        "Tip a bottle",
        "Kitchen",
        "stand",
        "Lift a bottle and bring its neck over a cup, then return it upright.",
    ),
    "wipe": (
        "Wipe the counter",
        "Household",
        "stand",
        "Slide a folded cleaning cloth across overlapping arcs of the counter.",
    ),
    "type": (
        "Type on a keyboard",
        "Desk",
        "sit",
        "Alternate hand taps and small lateral shifts over a compact keyboard.",
    ),
    "write": (
        "Write on a pad",
        "Desk",
        "sit",
        "Follow two rows of short pen strokes with a lifted return between rows.",
    ),
    "draw": (
        "Draw on paper",
        "Desk",
        "sit",
        "Trace an oval on a sketch pad while shifting the wrist and forearm.",
    ),
    "mouse": (
        "Use a computer mouse",
        "Desk",
        "sit",
        "Slide a mouse across the pad, pause, click and reposition.",
    ),
    "read": (
        "Read an open book",
        "Desk",
        "sit",
        "Lift a book in both hands and scan the facing pages.",
    ),
    "phone": (
        "Check a phone",
        "Desk",
        "sit",
        "Raise a phone with one hand, inspect the screen and lower it.",
    ),
    "pick_place": (
        "Move a block",
        "Desk",
        "sit",
        "Reach for a small block, lift it across the desk and release it on another mat.",
    ),
    "brush_teeth": (
        "Brush teeth",
        "Grooming",
        "stand",
        "Lift a toothbrush and make short alternating strokes near the mouth.",
    ),
    "brush_hair": (
        "Brush hair",
        "Grooming",
        "stand",
        "Lift a brush and make several passes along the side of the head.",
    ),
}


def _s(t, a, b):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def _gate(t, a, b, c, d):
    return _s(t, a, b) - _s(t, c, d)


def _vec(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1).astype(float)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def _rotation(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(c) + (3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R[..., axis, axis] = 1
    R[..., i, i] = c
    R[..., j, j] = c
    R[..., i, j] = -s
    R[..., j, i] = s
    return R


def _apply(R, v):
    return np.einsum("...ij,...j->...i", R, v)


def _arm(q, side, p, d, pron, arms, breadth, abd):
    """Solve in the left arm coordinates and use the mirrored joint axes on the right."""
    l1, l2 = 0.24 * arms, 0.22 * arms
    direction = _unit(d)
    pitch = q["spine.pitch"]
    wrist = p - 0.054 * direction
    rel = _apply(_rotation(0, -pitch), wrist) - [0.15 * breadth, 0.40, 0]
    # Undo shoulder abduction, then solve elbow angle by the law of cosines.
    x, y, z = _apply(_rotation(2, -abd), rel).T
    cos = (x * x + y * y + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    elbow = np.rad2deg(np.arccos(cos.clip(-0.865, 0.979)))
    sa = l2 * np.sin(np.deg2rad(elbow))
    twist = np.rad2deg(np.arcsin((-x / sa).clip(-0.83, 0.83)))
    flex = np.rad2deg(
        np.arctan2(z, -y)
        - np.arctan2(
            sa * np.cos(np.deg2rad(twist)), l1 + l2 * np.cos(np.deg2rad(elbow))
        )
    )
    # Orient the distal hand segment toward d after forearm rotation.
    R = (
        _rotation(0, pitch)
        @ _rotation(2, abd)
        @ _rotation(0, -flex)
        @ _rotation(1, -twist)
        @ _rotation(0, -elbow)
        @ _rotation(1, -pron)
    )
    dx, dy, dz = _apply(R.swapaxes(-1, -2), direction).T
    deviation = np.rad2deg(np.arctan2(dx, -dy))
    wf = np.rad2deg(np.arcsin(dz.clip(-1, 1)))
    q.update(
        {
            f"shoulder_{side}.abduction": abd,
            f"shoulder_{side}.flexion": flex.clip(-45, 128),
            f"shoulder_{side}.twist": twist,
            f"elbow_{side}.flexion": elbow,
            f"elbow_{side}.pronation": pron,
            f"wrist_{side}.deviation": deviation.clip(-35, 35),
            f"wrist_{side}.flexion": wf.clip(-45, 45),
        }
    )


def targets(name, t, seed, side, arms=1.0, breadth=1.0):
    """Joint targets in degrees. t is measured in seconds. Arm dimensions match the rig."""
    if side not in ("r", "l"):
        raise ValueError("Expected l or r")
    t = np.asarray(t, dtype=float).clip(0, 5)
    seed = int(seed)
    rng = np.random.default_rng(seed + 28051)
    phase = rng.uniform(-0.55, 0.55)
    a = 2 * np.pi * (rng.uniform(0.95, 1.05) * t + 0.024 * np.sin(2.3 * t + phase))
    k = 1 if side == "l" else -1
    sit = TASKS[name][2] == "sit"
    # Table surface 15.8 cm above the hip origin. All coordinates use the
    # positive ipsilateral axis for x, world up for y and forward for z.
    table = 0.158
    other = "r" if side == "l" else "l"
    q = {
        "spine.pitch": 4.0 + 0.40 * np.sin(0.45 * a + phase),
        "neck.pitch": 17.0 + 1.3 * np.sin(0.29 * a),
        "neck.yaw": 6.0 * k,
    }

    def arm(s, p, d=(-0.30, -0.15, 0.98), pron=66, abd=14):
        _arm(q, s, _vec(*p), _vec(*d), pron, arms, breadth, abd)

    if name in ("type", "read"):
        if name == "type":
            q["neck.pitch"] = 12.0 + 4 * np.cos(0.30 * a)
            q["neck.yaw"] = 3.0 * np.sin(0.43 * a)
            for n, b in enumerate([side, other]):
                w = 2.08 * a + np.pi * n + phase + 0.44 * np.sin(0.61 * a + n)
                click = 0.5 + 0.5 * np.cos(w)
                x = 0.077 + 0.018 * np.sin(0.54 * a + 2 * n)
                arm(
                    b,
                    (
                        x,
                        table + 0.059 - 0.008 * click,
                        0.358 + 0.012 * np.cos(0.83 * a + n),
                    ),
                    (-0.28, -0.12 - 0.092 * click, 1),
                    70.0,
                    12,
                )
        else:
            lift = _gate(t, 0.19, 1.34, 3.82, 4.89)
            q["neck.yaw"] = 7 * np.sin(0.48 * a + phase) * lift
            q["neck.pitch"] = 24.0 - 12.0 * lift + 1.6 * np.sin(0.33 * a)
            for n, b in enumerate([side, other]):
                arm(
                    b,
                    (
                        0.135 + 0.003 * np.sin(0.7 * a),
                        0.232 + 0.113 * lift + 0.004 * np.sin(0.61 * a + n),
                        0.359 - 0.052 * lift,
                    ),
                    (-0.27, 0.46 + 0.17 * lift, 0.78),
                    -6.0,
                    13.0,
                )
    elif name in ("brush_teeth", "brush_hair"):
        q["spine.pitch"] = 1.5 + 0.53 * np.cos(0.31 * a)
        up = _gate(t, 0.12, 1.1, 4.03, 4.91)
        if name == "brush_teeth":
            q["neck.pitch"] = 4.5 + 1.5 * np.sin(0.44 * a)
            q["neck.yaw"] = -k * 4 * np.sin(0.32 * a)
            stroke = np.sin(a * 2.60 + phase) * up
            arm(
                side,
                (
                    0.180 - 0.078 * up + 0.013 * stroke,
                    0.286 + 0.214 * up + 0.004 * np.cos(1.31 * a) * up,
                    0.330 - 0.119 * up + 0.007 * stroke,
                ),
                (-0.29, 0.46 + 0.35 * up, 0.86 - 1.14 * up),
                19.0,
                22.0 + 6.0 * up,
            )
        else:
            q["neck.pitch"] = 4.0 + 2 * np.cos(0.4 * a)
            q["neck.roll"] = k * 5.5 * up
            w = 0.965 * a + phase + 0.3 * np.sin(0.56 * a)
            sweep = 0.5 + 0.5 * np.cos(w)
            arm(
                side,
                (
                    0.238 - 0.062 * up + 0.028 * up * np.maximum(np.sin(w), 0) ** 2,
                    0.307 + up * (0.204 + 0.115 * sweep),
                    0.320 - up * (0.244 - 0.035 * np.cos(w)),
                ),
                (-0.24, 0.36 + 0.58 * up, 0.85 - 0.96 * up),
                9.0 + 11.0 * up,
                30.0 + up * (23.0 + 14.0 * sweep),
            )
    else:
        up = _gate(t, 0.55, 2.02, 2.95, 4.58)
        if name == "drink":
            q["neck.pitch"] = 9.0 - 17.0 * up
            q["neck.yaw"] = k * (6.0 - 5.0 * up)
            arm(
                side,
                (0.17 - 0.087 * up, table + 0.074 + 0.248 * up, 0.362 - 0.182 * up),
                (-0.25, 0.27 + 0.56 * up, 0.91 - 1.24 * up),
                -8.0 + 14 * up,
                14 + 6 * up,
            )
        elif name == "eat":
            up = _gate(t, 0.76, 1.96, 2.61, 3.88)
            scoop = _gate(t, 0.08, 0.64, 3.99, 4.84)
            q["neck.pitch"] = 16.0 - 11.0 * up
            q["neck.yaw"] = k * (5.0 - 4.0 * up)
            q["spine.pitch"] = 5.6 + 2 * up + 0.5 * np.sin(0.33 * a)
            arm(
                side,
                (
                    0.149 - 0.059 * up - 0.018 * scoop,
                    table + 0.134 + 0.185 * up - 0.017 * scoop,
                    0.351 - 0.152 * up + 0.028 * scoop,
                ),
                (-0.40, 0.16 + 0.63 * up, 0.89 - 1.16 * up),
                15 + 4 * up,
                18 + 4 * up,
            )
        elif name == "stir":
            w = 1.08 * a + phase
            arm(
                side,
                (
                    0.103 + 0.042 * np.cos(w),
                    table + 0.169 + 0.005 * np.cos(2 * w),
                    0.362 + 0.037 * np.sin(w),
                ),
                (-0.41, 0.13 + 0.042 * np.cos(w), 0.96),
                15.0 + 8 * np.cos(w),
                17.0,
            )
        elif name == "wipe":
            q["spine.pitch"] = 6.5 + 1.5 * np.sin(0.61 * a)
            w = 0.79 * a + phase
            arm(
                side,
                (
                    0.117 + 0.116 * np.cos(w),
                    table + 0.041 + 0.002 * np.cos(0.42 * a),
                    0.336 + 0.055 * np.sin(w) + 0.018 * np.sin(0.32 * a),
                ),
                (-0.39 + 0.13 * np.cos(w), -0.057, 0.99),
                72.0,
                17.0 + 5 * np.cos(w),
            )
        elif name == "pour":
            tip = _gate(t, 1.18, 2.27, 3.08, 4.1)
            q["neck.pitch"] = 15.0 + 1.8 * np.cos(0.45 * a)
            arm(
                side,
                (0.208 - 0.051 * up, table + 0.105 + 0.127 * up, 0.336 + 0.059 * up),
                (-0.4, 0.28 + 0.26 * up, 0.93),
                -4 + 60 * tip,
                16.0 + 4 * up,
            )
        elif name == "phone":
            q["neck.pitch"] = 19.0 - 11 * up
            q["neck.yaw"] = k * (14.0 - 5 * up)
            arm(
                side,
                (
                    0.146 - 0.057 * up,
                    0.230 + 0.147 * up + 0.005 * np.sin(0.62 * a),
                    0.334 - 0.048 * up,
                ),
                (-0.53, 0.32 + 0.44 * up, 0.87 - 0.51 * up),
                -13.0 + 3 * np.sin(1.1 * a),
                13.0,
            )
        elif name in ("write", "draw"):
            if name == "draw":
                x = 0.091 + 0.051 * np.cos(0.49 * a)
                z = 0.351 + 0.045 * np.sin(0.49 * a)
                h = 0.002 * np.sin(0.99 * a)
            else:
                line = _s(t, 2.24, 2.82)
                prog = _s(t, 0.14, 2.23) - line + _s(t, 2.83, 4.87)
                x = 0.104 + k * (0.105 * prog - 0.052) + 0.005 * np.sin(2.95 * a)
                z = 0.386 - 0.049 * line + 0.009 * np.sin(2.71 * a + 0.3 * np.sin(a))
                h = 0.015 * _gate(t, 2.15, 2.33, 2.72, 2.91)
            arm(
                side,
                (x, table + 0.077 + h, z),
                (-0.50, 0.01, 0.96),
                31.0 + 4 * np.sin(0.76 * a),
                15.0,
            )
        elif name == "mouse":
            x = 0.174 + 0.046 * (
                _gate(t, 0.27, 0.94, 1.45, 2.2) - _gate(t, 2.51, 3.11, 3.89, 4.74)
            )
            click = _gate(t, 0.99, 1.12, 1.21, 1.37) + _gate(t, 3.23, 3.37, 3.47, 3.65)
            z = (
                0.351
                + 0.036 * _gate(t, 0.43, 1.08, 2.21, 3.11)
                - 0.014 * _gate(t, 3.42, 4.0, 4.35, 4.8)
            )
            arm(
                side,
                (x, table + 0.051 - 0.003 * click, z),
                (-0.18, -0.05 - 0.081 * click, 0.97),
                72.0,
                14.0,
            )
        elif name == "pick_place":
            reach = _gate(t, 0.05, 1.0, 3.90, 4.95)
            lift = _gate(t, 1.25, 1.88, 2.96, 3.6)
            cross = _s(t, 1.64, 3.22)
            arm(
                side,
                (
                    0.177 + reach * (0.032 - 0.186 * cross),
                    table + 0.118 - 0.040 * reach + 0.115 * lift,
                    0.284 + 0.077 * reach,
                ),
                (-0.24, -0.32, 0.92),
                66.0,
                14.0 + 3 * reach * (1 - cross),
            )
        else:
            raise KeyError(name)
        if sit and name != "phone":
            arm(
                other,
                (
                    0.174 + 0.009 * np.sin(0.39 * a),
                    table + 0.037,
                    0.338 + 0.008 * np.sin(0.31 * a),
                ),
                (-0.26, -0.064, 0.97),
                69.0,
                14.0,
            )
    return {key: np.broadcast_to(val, t.shape).copy() for key, val in q.items()}


def curl(name, t, side):
    """Two finger-flexion targets in radians for the paired left and right hands."""
    t = np.asarray(t, dtype=float)
    y = np.full((len(t), 2), 0.19)
    j = 0 if side == "l" else 1
    if name == "type":
        y[:, j] = 0.13 + 0.074 * np.sin(2 * np.pi * 2.08 * t)
        y[:, 1 - j] = 0.14 - 0.07 * np.sin(2 * np.pi * 2.04 * t)
    elif name == "read":
        y[:] = 0.49
    elif name == "pick_place":
        y[:, j] = 0.17 + 0.64 * _gate(t, 0.80, 1.18, 3.62, 3.98)
    elif name in ("mouse", "wipe"):
        y[:, j] = 0.12
    else:
        y[:, j] = 0.65 if name in ("drink", "pour", "phone") else 0.91
    return y


def _aim(axis):
    """A right-handed frame whose second column is the desired shaft axis."""
    y = _unit(axis)
    hint = np.where((np.abs(y[:, 0]) > 0.94)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    z = _unit(np.cross(hint, y))
    return np.stack([np.cross(y, z), y, z], axis=-1)


def props(name, rig, side):
    """Return rigid visual geometry with world poses at the actual recorded frame times."""
    t = np.asarray(rig["times"])
    n = len(t)
    k = 1 if side == "l" else -1
    items = []

    def point(bone, offset):
        j = list(rig["bones"]).index(bone)
        return rig["pos"][:, j] + _apply(rig["rot"][:, j], offset)

    H = point("handbody_" + side, [0, -0.054, 0])
    grip = point("handbody_" + side, [-k * 0.021, -0.058, 0.002])
    mouth = point("headbody", [0, 0.048, 0.087])
    desk = float(np.median(point("base", [0, 0, 0])[:, 1]) + 0.158)

    def add(label, shape, size, rgb, p, R=None):
        pose = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        pose[:, :3, 3] = p
        if R is not None:
            pose[:, :3, :3] = R
        items.append((label, shape, tuple(size), tuple(rgb), pose))

    def box(label, size, rgb, p, R=None):
        add(label, "box", size, rgb, p, R)

    def ball(label, size, rgb, p, R=None):
        add(label, "sphere", size, rgb, p, R)

    def tube(label, r, h, rgb, p, R=None):
        add(label, "cylinder", (r, h, r), rgb, p, R)

    def local(p, R, x, y, z):
        return p + _apply(R, _vec(x, y, z))

    def tabletop(x, y, z):
        return _vec(k * x, desk + y, z)

    def at_height(p, y):
        out = p.copy()
        out[:, 1] = y
        return out

    def cup(label, p, r, h, rgb, R):
        tube(label, r, h, rgb, p, R)
        tube(label + "_lip", r + 0.002, 0.003, ivory, local(p, R, 0, h, 0), R)
        tube(label + "_inside", r - 0.003, 0.001, tea, local(p, R, 0, h + 0.003, 0), R)
        tube(
            label + "_stripe", r + 0.001, 0.004, ivory, local(p, R, 0, -h * 0.58, 0), R
        )

    wood = (176, 127, 88)
    oak = (206, 160, 112)
    ivory = (242, 235, 217)
    dark = (41, 56, 65)
    mid = (76, 91, 105)
    metal = (180, 194, 196)
    ink = (31, 76, 119)
    tea = (79, 48, 27)
    teal = (23, 135, 135)
    gold = (236, 155, 59)
    red = (207, 70, 52)
    if name not in ("brush_hair", "brush_teeth", "phone", "read"):
        box("worktop", (0.462, 0.013, 0.213), oak, (0, desk - 0.013, 0.425))
        box("wood_edge", (0.462, 0.006, 0.213), wood, (0, desk - 0.028, 0.425))
        for i, (x, z) in enumerate(
            [(-0.399, 0.257), (0.399, 0.257), (-0.399, 0.586), (0.399, 0.586)]
        ):
            box(
                f"leg_{i}",
                (0.024, (desk - 0.032) / 2, 0.024),
                wood,
                (x, (desk - 0.032) / 2, z),
            )
    if name == "drink":
        sip = _gate(t, 1.68, 2.26, 2.74, 3.32)
        R = _rotation(0, -25 * sip)
        center = H + [-k * 0.075, -0.003, 0]
        # Bring the inside rim to the measured lip landmark during the sip.
        target = mouth + [0.0, -0.004, 0.006] - _apply(R, [0, 0.071, -0.04])
        center += (target - center) * sip[:, None]
        center[:, 1] = np.maximum(center[:, 1], desk + 0.071)
        cup("tumbler", center, 0.040, 0.069, teal, R)
        for j, f in enumerate([-1, 1]):
            box(
                "mug_link_" + str(j),
                (0.017, 0.005, 0.006),
                teal,
                local(center, R, k * 0.054, 0.034 * f, 0),
                R,
            )
        box(
            "mug_handle",
            (0.005, 0.037, 0.006),
            teal,
            local(center, R, k * 0.069, 0, 0),
            R,
        )
    elif name in ("eat", "stir"):
        x = 0.071 if name == "eat" else 0.082
        z = 0.407 if name == "eat" else 0.357
        for j, (r, h, y) in enumerate(
            [
                (0.053, 0.008, 0.008),
                (0.067, 0.013, 0.025),
                (0.082, 0.012, 0.046),
                (0.089, 0.004, 0.061),
            ]
        ):
            tube(f"bowl_{j}", r, h, ivory if j != 2 else teal, tabletop(x, y, z))
        tube("soup", 0.081, 0.002, (212, 116, 58), tabletop(x, 0.064, z))
        if name == "eat":
            up = _gate(t, 0.9, 1.93, 2.66, 3.72)
            direction = (1 - up[:, None]) * _unit(
                np.array([-k * 0.041, -0.077, 0.027])
            ) + up[:, None] * _unit(mouth - grip + [0, -0.002, 0.012])
            axis = _unit(direction)
            length = 0.088
        else:
            axis = _unit(
                _vec(
                    -k * 0.004 + 0.18 * (k * 0.082 - grip[:, 0]),
                    -0.095,
                    0.18 * (0.357 - grip[:, 2]),
                )
            )
            length = 0.094
        R = _aim(axis)
        tube(
            "spoon_handle",
            0.0055,
            (length + 0.053) / 2,
            metal,
            grip + axis * ((length - 0.053) / 2),
            R,
        )
        ball("spoon_bowl", (0.017, 0.024, 0.007), metal, grip + length * axis, R)
        ball("spoon_grip", (0.008, 0.034, 0.008), ink, grip - 0.024 * axis, R)
    elif name == "pour":
        tip = _gate(t, 1.18, 2.27, 3.08, 4.1)
        R = _rotation(2, k * 106 * tip)
        p = H + _apply(R, [-k * 0.044, 0.0, 0.0])
        p[:, 1] = np.maximum(desk + 0.100, p[:, 1])
        tube("bottle", 0.038, 0.098, (41, 113, 105), p, R)
        ball(
            "bottle_shoulder",
            (0.038, 0.028, 0.038),
            (41, 113, 105),
            local(p, R, 0, 0.097, 0),
            R,
        )
        tube("neck", 0.016, 0.024, teal, local(p, R, 0, 0.134, 0), R)
        tube("opening", 0.017, 0.002, dark, local(p, R, 0, 0.158, 0), R)
        tube("label", 0.039, 0.031, ivory, local(p, R, 0, -0.018, 0), R)
        tube("label_band", 0.0395, 0.006, gold, local(p, R, 0, -0.005, 0), R)
        cup("cup", tabletop(0.017, 0.054, 0.373), 0.041, 0.054, red, np.eye(3))
    elif name == "wipe":
        p = at_height(H, desk + 0.007)
        R = _rotation(1, -k * 15.0)
        box("cloth", (0.061, 0.007, 0.080), teal, p, R)
        for i, d in enumerate([-0.051, 0.051]):
            box(
                "cloth_band_" + str(i),
                (0.003, 0.0009, 0.079),
                ivory,
                local(p, R, d, 0.007, 0),
                R,
            )
    elif name == "type":
        box("keyboard", (0.166, 0.005, 0.071), dark, tabletop(0, 0.005, 0.411))
        for row in range(4):
            for col in range(12):
                if row == 0 and 4 <= col <= 7:
                    continue
                x = (col - 5.5) * 0.026 + row * 0.0015
                box(
                    f"key_{row}_{col}",
                    (0.0116, 0.0028, 0.0115),
                    teal if col == 11 and row == 1 else (130, 146, 150),
                    (x, desk + 0.0128, 0.371 + 0.027 * row),
                )
        box("space_bar", (0.050, 0.0028, 0.0115), metal, (0, desk + 0.0128, 0.371))
        box("status", (0.01, 0.001, 0.002), gold, (0.134, desk + 0.010, 0.474))
    elif name in ("write", "draw"):
        box("pad_cover", (0.121, 0.003, 0.093), ink, tabletop(0.055, 0.003, 0.401))
        box(
            "paper",
            (0.116, 0.0018, 0.088),
            (252, 246, 228),
            tabletop(0.055, 0.0078, 0.401),
        )
        box("edge", (0.004, 0.001, 0.087), red, tabletop(-0.054, 0.010, 0.401))
        if name == "write":
            for i in range(4):
                box(
                    f"rule_{i}",
                    (0.091, 0.0004, 0.0008),
                    (147, 191, 200),
                    tabletop(0.056, 0.0099, 0.342 + 0.034 * i),
                )
        # A rigid pen with a flat page contact except during the return between lines.
        lift = 0.015 * _gate(t, 2.15, 2.33, 2.72, 2.91) if name == "write" else t * 0.0
        axis = _unit(
            _vec(
                np.full(n, -k * 0.028),
                desk + 0.010 + lift - grip[:, 1],
                np.full(n, 0.024),
            )
        )
        tip = at_height(grip, desk + 0.010 + lift) + [-k * 0.028, 0, 0.024]
        R = _aim(axis)
        tube(
            "barrel",
            0.0057,
            0.067,
            gold if name == "draw" else ink,
            tip - 0.075 * axis,
            R,
        )
        tube("point", 0.0026, 0.005, dark, tip - 0.005 * axis, R)
        tube("clip", 0.006, 0.012, metal, tip - 0.127 * axis, R)
        tube("cap", 0.006, 0.008, red, tip - 0.147 * axis, R)
    elif name == "mouse":
        box("mat", (0.126, 0.002, 0.127), (58, 86, 97), tabletop(0.177, 0.002, 0.379))
        R = _rotation(1, -k * 10.0)
        p = at_height(H, desk + 0.016) + [0, 0, 0.014]
        ball("mouse", (0.036, 0.017, 0.056), ivory, p, R)
        ball("wheel", (0.005, 0.006, 0.012), dark, local(p, R, 0, 0.014, 0.026), R)
        box("mouse_base", (0.025, 0.003, 0.039), dark, local(p, R, 0, -0.010, 0), R)
    elif name == "pick_place":
        contact = _gate(t, 1.06, 1.25, 3.62, 3.88)
        p0 = tabletop(0.209 - 0.186 * _s(t, 1.64, 3.22), 0.032, 0.361)
        for j, z in enumerate([0.209, 0.023]):
            box(
                f"target_{j}",
                (0.059, 0.002, 0.057),
                teal if j else ink,
                tabletop(z, 0.002, 0.361),
            )
        p = H + [0, -0.047, 0]
        center = p0 + (p - p0) * contact[:, None]
        center[:, 1] = np.maximum(desk + 0.032, center[:, 1])
        box("block", (0.028, 0.028, 0.028), gold, center)
        ball("block_mark", (0.011, 0.011, 0.001), red, center + [0, 0, 0.028])
    elif name == "phone":
        p = H + [-k * 0.033, 0.026, 0.005]
        R = _rotation(1, k * 11) @ _rotation(0, 23 + 4 * np.cos(t * 2.4))
        box("phone", (0.036, 0.073, 0.006), dark, p, R)
        box(
            "display",
            (0.032, 0.066, 0.001),
            (97, 181, 204),
            local(p, R, 0, 0, -0.006),
            R,
        )
        for j in range(3):
            box(
                f"line_{j}",
                (0.021, 0.002, 0.0007),
                ivory,
                local(p, R, 0, 0.024 - 0.011 * j, -0.0072),
                R,
            )
        box("camera", (0.009, 0.015, 0.002), mid, local(p, R, -0.022, 0.050, 0.007), R)
        for j in range(2):
            ball(
                f"lens_{j}",
                (0.006, 0.006, 0.001),
                dark,
                local(p, R, -0.022, 0.043 + 0.014 * j, 0.009),
                R,
            )
    elif name == "read":
        right = point("handbody_r", [0, -0.054, 0])
        left = point("handbody_l", [0, -0.054, 0])
        center = (right + left) / 2 + [0, 0.017, 0.008]
        Q = _rotation(0, 41.0 - 12 * _gate(t, 0.19, 1.34, 3.82, 4.89))
        box("spine", (0.008, 0.092, 0.012), tea, center, Q)
        for i, s in enumerate([-1, 1]):
            R = Q @ _rotation(1, s * 9.0)
            box(
                f"cover_{i}",
                (0.06, 0.092, 0.004),
                ink,
                local(center, R, s * 0.060, 0, 0),
                R,
            )
            box(
                f"pages_{i}",
                (0.057, 0.088, 0.007),
                ivory,
                local(center, R, s * 0.060, 0, -0.010),
                R,
            )
            for v in range(6):
                box(
                    f"text_{i}_{v}",
                    (0.040, 0.0014, 0.0004),
                    mid,
                    local(center, R, s * 0.059, 0.055 - 0.015 * v, -0.017),
                    R,
                )
            box(
                f"stripe_{i}",
                (0.060, 0.005, 0.0007),
                gold,
                local(center, R, s * 0.060, 0.065, 0.004),
                R,
            )
    elif name == "brush_teeth":
        up = _gate(t, 0.17, 1.05, 4.10, 4.84)
        axis = _unit(
            up[:, None] * _unit(mouth - grip + _vec(0.006 * np.sin(6.0 * t), 0, 0.013))
            + (1 - up[:, None]) * np.array([-k * 0.37, 0.88, -0.19])
        )
        R = _aim(axis)
        tube("brush_handle", 0.008, 0.055, teal, grip, R)
        tube("brush_neck", 0.004, 0.036, ivory, grip + 0.083 * axis, R)
        ball(
            "brush_head", (0.009, 0.015, 0.008), (129, 206, 209), grip + 0.120 * axis, R
        )
    elif name == "brush_hair":
        up = _gate(t, 0.14, 1.05, 4.05, 4.91)
        scalp = point("headbody", [k * 0.098, 0.150, -0.003])
        goal = scalp.copy()
        goal[:, 1] = np.clip(
            grip[:, 1] + 0.072, scalp[:, 1] - 0.043, scalp[:, 1] + 0.066
        )
        axis = _unit(
            up[:, None] * _unit(goal - grip)
            + (1 - up[:, None]) * np.array([-k * 0.17, 0.96, -0.21])
        )
        R = _aim(axis)
        tube("hairbrush_handle", 0.014, 0.069, wood, grip, R)
        ball("paddle", (0.034, 0.051, 0.025), wood, grip + 0.102 * axis, R)
        ball(
            "bristles",
            (0.031, 0.046, 0.024),
            dark,
            grip + 0.102 * axis + [-k * 0.015, 0, 0],
            R,
        )
    else:
        raise KeyError(name)
    return items


def verify():
    """Run the object suite with the standard seed and check where the tools finish."""
    from .core import simulate

    rows = {}
    for name in TASKS:
        rig, metadata = simulate(name, seed=42, side="r")
        if not metadata["passed"]:
            raise AssertionError((name, metadata["mechanics"]))
        labels = list(rig["prop_label"])
        if len(labels) != len(set(labels)) or len(labels) == 0:
            raise AssertionError(name)
        pose = rig["prop_pose"]
        R = pose[:, :, :3, :3]
        np.testing.assert_allclose(
            R.swapaxes(-2, -1) @ R, np.broadcast_to(np.eye(3), R.shape), atol=1e-7
        )
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-7)
        result = {
            "parts": len(labels),
            "peak_rms_deg": metadata["mechanics"]["max_rms"],
        }
        if name in ("drink", "eat", "brush_teeth"):
            k = list(rig["bones"]).index("headbody")
            mouth = rig["pos"][:, k] + rig["rot"][:, k] @ [0, 0.048, 0.087]
            label = {
                "drink": "tumbler_lip",
                "eat": "spoon_bowl",
                "brush_teeth": "brush_head",
            }[name]
            tool = pose[labels.index(label)]
            point = tool[:, :3, 3].copy()
            if name == "drink":
                point += tool[:, :3, :3] @ [0, 0, -0.04]
            distance = np.linalg.norm(point - mouth, axis=1)
            if distance.min() > 0.03 or distance[0] < 0.12:
                raise AssertionError((name, distance.min()))
            result["closest_lip_m"] = float(distance.min())
        elif name == "pick_place":
            path = pose[labels.index("block"), :, :3, 3]
            if np.ptp(path[:, 1]) < 0.09 or np.abs(path[-1, 0] - path[0, 0]) < 0.15:
                raise AssertionError(name)
        elif name in ("draw", "write"):
            tip = pose[labels.index("point")]
            tip_y = (tip[:, :3, 3] + tip[:, :3, :3] @ [0, 0.005, 0])[:, 1]
            if np.ptp(tip_y) > (0.016 if name == "write" else 0.0001):
                raise AssertionError(name)
        rows[name] = result
    return rows


if __name__ == "__main__":
    for name, result in verify().items():
        print(name, result)
