"""Play activities. Joints are controlled by the arm IK from everyday.objects.
The mallets and toys are visual props. Contact and sound are not simulated.
"""

import numpy as np

from .objects import _aim, _apply, _arm, _gate, _s, _unit, _vec

TASKS = {
    "drum_pads": (
        "Play two drum pads",
        "Play",
        "sit",
        "Alternate short mallet strokes on two tabletop percussion pads.",
    ),
    "gamepad": (
        "Steer with a gamepad",
        "Play",
        "sit",
        "Hold the controller with both hands, then tilt and turn it through successive bends.",
    ),
    "maraca": (
        "Shake a maraca",
        "Play",
        "sit",
        "Raise a hand shaker, play two rhythmic bursts and lower it.",
    ),
    "stack_blocks": (
        "Build a block tower",
        "Play",
        "sit",
        "Grasp a toy brick, carry it over two smaller bricks and release it on top.",
    ),
}


def _beat(t, off):
    return (
        0.5 + 0.5 * np.cos(2 * np.pi * (1.46 * t + 0.031 * np.sin(3.1 * t) + 0.5 * off))
    ) ** 2


def _steer(t):
    return 19 * np.sin(3.6 * t + 0.21 * np.sin(2.1 * t)) + 4 * np.sin(5.3 * t)


def _shake(t):
    gate = _gate(t, 0.48, 0.91, 2.04, 2.42) + _gate(t, 2.60, 2.97, 4.12, 4.58)
    phi = 2 * np.pi * (2.54 * t + 0.042 * np.sin(4 * t))
    return gate * np.sin(phi), gate * np.cos(phi)


def targets(name, t, seed, side, arms=1.0, breadth=1.0):
    t = np.clip(np.asarray(t, float), 0.0, 5.0)
    k = 1 if side == "l" else -1
    other = "r" if side == "l" else "l"
    phase = np.random.default_rng(int(seed) + 383).uniform(-0.7, 0.7)
    breath = np.sin(2.36 * t + phase)
    q = {
        "spine.pitch": 3.4 + 0.33 * breath,
        "neck.pitch": 14.0 + 1.2 * breath,
        "neck.yaw": k * 4.0 * np.sin(3.0 * t),
    }

    def arm(s, p, d, pron, abd):
        _arm(q, s, _vec(*p), _vec(*d), pron, arms, breadth, abd)

    if name == "drum_pads":
        for j, b in enumerate([side, other]):
            beat = _beat(t, j)
            arm(
                b,
                (
                    0.144 + 0.009 * np.cos(4.0 * t + j + phase),
                    0.357 - 0.049 * beat,
                    0.315 + 0.016 * beat,
                ),
                (-0.25, 0.35 - 0.33 * beat, 0.95),
                28 + 6 * beat,
                16.0,
            )
    elif name == "gamepad":
        q["neck.pitch"] = 4.0 + 1.8 * breath
        roll = np.deg2rad(_steer(t))
        q["neck.roll"] = 4.0 * np.sin(3.6 * t - 0.36)
        for j, s in enumerate(["l", "r"]):
            f = 1 - 2 * j
            arm(
                s,
                (
                    0.087 * np.cos(roll) + f * 0.015 * np.sin(3.6 * t - 0.22),
                    0.283 + 0.087 * f * np.sin(roll) + 0.017 * breath,
                    0.329 + 0.012 * np.sin(2.4 * t) - f * 0.014 * np.sin(3.6 * t),
                ),
                (-0.49, 0.24 + 0.07 * f * np.cos(4.3 * t), 0.89),
                18.0 - f * 8 * np.sin(3.6 * t),
                15.0,
            )
    elif name == "maraca":
        rise = _gate(t, 0.1, 0.89, 4.23, 4.91)
        q["neck.pitch"] = 4.0 + 8.0 * (1.0 - rise)
        q["neck.yaw"] = k * (8.0 + 8.0 * rise + 2 * breath)
        a, b = _shake(t)
        arm(
            side,
            (
                0.197 + 0.041 * rise + 0.011 * b,
                0.267 + 0.181 * rise + 0.031 * a,
                0.314 - 0.042 * rise + 0.023 * b,
            ),
            (-0.23, 0.31 + 0.31 * rise + 0.14 * a, 0.89 - 0.24 * rise + 0.11 * b),
            14.0 + 12.0 * b,
            19.0 + 9.0 * rise,
        )
    elif name == "stack_blocks":
        reach = _gate(t, 0.05, 0.94, 4.02, 4.94)
        lift = _gate(t, 1.17, 1.98, 3.12, 3.83)
        cross = _s(t, 1.82, 3.13)
        q["neck.yaw"] = k * (17.0 - 16.0 * cross)
        arm(
            side,
            (
                0.169 + reach * (0.066 - 0.207 * cross),
                0.31 + reach * (-0.079 + 0.145 * lift + 0.10 * cross * (1 - lift)),
                0.276 + 0.082 * reach,
            ),
            (-0.27, -0.28, 0.95),
            68.0,
            15.0 + 3.0 * reach * (1 - cross),
        )
        arm(
            other,
            (0.171 + 0.008 * breath, 0.198, 0.345),
            (-0.23, -0.06, 0.97),
            69.0,
            14.0,
        )
    else:
        raise KeyError(name)
    return {j: np.broadcast_to(v, t.shape).copy() for j, v in q.items()}


def curl(name, t, side):
    t = np.asarray(t, dtype=float)
    c = np.full((len(t), 2), 0.16)
    j = int(side == "r")
    if name == "stack_blocks":
        c[:, j] = 0.13 + 0.67 * _gate(t, 0.79, 1.13, 3.88, 4.13)
    elif name == "gamepad":
        c[:, j] = 0.56 + 0.10 * np.sin(13.0 * t)
        c[:, 1 - j] = 0.54 - 0.06 * np.sin(8.0 * t)
    elif name == "drum_pads":
        c[:] = 0.88
    elif name == "maraca":
        c[:, j] = 0.94
    return c


def props(name, rig, side):
    t = np.asarray(rig["times"])
    n = len(t)
    k = 1 if side == "l" else -1

    def point(body, d):
        j = list(rig["bones"]).index(body)
        return rig["pos"][:, j] + _apply(rig["rot"][:, j], d)

    def palm(s):
        return point("handbody_" + s, [0.0, -0.054, 0.0])

    def grip(s):
        return point("handbody_" + s, [-0.021 if s == "l" else 0.021, -0.058, 0.002])

    items = []

    def add(label, kind, size, rgb, pos, R=None):
        P = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        P[:, :3, 3] = pos
        if R is not None:
            P[:, :3, :3] = R
        items.append((label, kind, size, rgb, P))

    def box(label, size, rgb, pos, R=None):
        add(label, "box", size, rgb, pos, R)

    def ball(label, size, rgb, pos, R=None):
        add(label, "sphere", size, rgb, pos, R)

    def tube(label, r, h, rgb, pos, R=None):
        add(label, "cylinder", (r, h, r), rgb, pos, R)

    dark = (42, 55, 65)
    white = (235, 225, 200)
    red = (217, 70, 49)
    gold = (247, 180, 54)
    teal = (23, 149, 150)
    blue = (37, 83, 144)
    wood = (182, 124, 83)
    desk = float(np.median(point("base", [0.0, 0.0, 0.0])[:, 1]) + 0.158)
    if name in ("drum_pads", "stack_blocks"):
        box("desk", (0.44, 0.015, 0.202), (211, 165, 118), (0, desk - 0.015, 0.423))
        for i, (x, z) in enumerate(
            [(-0.39, 0.264), (0.39, 0.264), (-0.39, 0.579), (0.39, 0.579)]
        ):
            box(
                f"post_{i}",
                (0.024, (desk - 0.030) / 2, 0.024),
                wood,
                (x, (desk - 0.030) / 2, z),
            )
    if name == "drum_pads":
        for j, s in enumerate([side, "r" if side == "l" else "l"]):
            f = 1 if s == "l" else -1
            color = teal if j == 0 else red
            tube("pad_" + s, 0.095, 0.024, color, (f * 0.118, desk + 0.024, 0.452))
            tube("rim_" + s, 0.097, 0.005, dark, (f * 0.118, desk + 0.052, 0.452))
            tube("skin_" + s, 0.086, 0.003, white, (f * 0.118, desk + 0.059, 0.452))
            g = grip(s)
            height = desk + 0.079 + 0.143 * (1 - _beat(t, j))
            dy = np.clip((height - g[:, 1]) / 0.153, -0.94, 0.94)
            axis = _vec(-f * 0.09, dy, np.sqrt(1 - 0.09**2 - dy**2))
            R = _aim(axis)
            tube("mallet_" + s, 0.006, 0.108, wood, g + 0.045 * axis, R)
            ball("felt_" + s, (0.017, 0.017, 0.017), color, g + 0.153 * axis)
            tube("grip_" + s, 0.009, 0.042, dark, g - 0.017 * axis, R)
    elif name == "gamepad":
        l, r = palm("l"), palm("r")
        x = _unit(l - r)
        z = _unit(np.cross(x, [0.0, 1.0, 0.24]))
        R = np.stack([x, np.cross(z, x), z], axis=-1)
        center = 0.5 * (l + r) + [0, 0.002, 0.013]

        def local(x, y, z):
            return center + _apply(R, [x, y, z])

        box("controller", (0.069, 0.016, 0.041), dark, center, R)
        box("light_bar", (0.032, 0.004, 0.0018), teal, local(0, 0.003, 0.041), R)
        for j, f in enumerate([1, -1]):
            ball(
                f"handle_{j}",
                (0.025, 0.022, 0.054),
                blue if j else red,
                local(f * 0.064, 0, -0.008),
                R,
            )
            tube(f"stick_{j}", 0.010, 0.009, dark, local(f * 0.037, 0.021, -0.007), R)
            tube(f"cap_{j}", 0.012, 0.004, white, local(f * 0.037, 0.032, -0.007), R)
        for j, (x, z) in enumerate([(0, 0.011), (0.011, 0), (0, -0.011), (-0.011, 0)]):
            tube(
                f"button_{j}",
                0.004,
                0.004,
                [gold, teal, red, white][j],
                local(0.052 + x, 0.019, 0.019 + z),
                R,
            )
        for j, s in enumerate([(0.005, 0.004, 0.014), (0.014, 0.004, 0.005)]):
            box(f"dpad_{j}", s, white, local(-0.051, 0.019, 0.017), R)
    elif name == "maraca":
        p = grip(side)
        a, b = _shake(t)
        axis = _unit(_vec(-k * 0.11 + k * 0.07 * a, 1.0 - 0.12 * b, 0.16 + 0.46 * b))
        R = _aim(axis)
        tube("handle", 0.013, 0.082, wood, p + 0.019 * axis, R)
        ball("endcap", (0.018, 0.020, 0.018), red, p - 0.066 * axis, R)
        ball("shaker", (0.048, 0.067, 0.048), gold, p + 0.141 * axis, R)
        for j, (offset, r, color) in enumerate(
            [(-0.023, 0.046, teal), (0, 0.049, red), (0.023, 0.046, teal)]
        ):
            tube(f"band_{j}", r, 0.006, color, p + (0.141 + offset) * axis, R)
    elif name == "stack_blocks":
        box("base_board", (0.091, 0.002, 0.068), dark, (k * 0.028, desk + 0.002, 0.358))
        box("source_mat", (0.058, 0.002, 0.057), blue, (k * 0.235, desk + 0.002, 0.358))
        for j, color in enumerate((teal, red)):
            p = np.array([k * 0.028, desk + 0.029 + 0.05 * j, 0.358])
            box(f"tower_{j}", (0.039 - 0.006 * j, 0.025, 0.036 - 0.005 * j), color, p)
            box(
                f"inlay_{j}",
                (0.011, 0.010, 0.001),
                white,
                p + [0.0, 0.0, 0.036 - 0.005 * j],
            )
        cross = _s(t, 1.82, 3.13)
        held = _gate(t, 1.02, 1.17, 3.83, 4.01)
        base = _vec(k * (0.235 - 0.207 * cross), desk + 0.029 + 0.100 * cross, 0.358)
        p = base + (palm(side) - [0, 0.044, 0] - base) * held[:, None]
        p[:, 1] = np.maximum(p[:, 1], base[:, 1])
        box("top_block", (0.026, 0.025, 0.026), gold, p)
        ball("inlay", (0.011, 0.011, 0.001), blue, p + [0, 0, 0.026])
    else:
        raise KeyError(name)
    return items
