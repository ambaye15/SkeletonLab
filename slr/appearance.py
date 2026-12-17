"""Render-only details. Every new surface inherits an explicit transform."""

import numpy as np
from dataclasses import replace


def dress(s, c, m):
    names = list(s["names"])
    pos = list(s["pos"].transpose(1, 0, 2))
    rot = list(s["rot"].transpose(1, 0, 2, 3))
    size = list(s["size"])
    colors = list(s["color"])
    person = list(s["person"])
    box = list(s["box"])

    def add(name, p, r, shape, col, subject=True, cube=False):
        names.append(name)
        pos.append(p)
        rot.append(r)
        size.append(shape)
        colors.append(col)
        person.append(subject)
        box.append(cube)

    def attach(name, part, offset, radii, col):
        j = names.index(part)
        add(
            name,
            pos[j] + rot[j] @ (c.scale * np.array(offset)),
            rot[j],
            c.scale * np.array(radii),
            col,
        )

    def fixed(name, at, half, col):
        add(
            name,
            np.tile(np.array(at) * c.scale, (len(m["t"]), 1)),
            np.tile(np.eye(3), (len(m["t"]), 1, 1)),
            np.array(half) * c.scale,
            col,
            False,
            True,
        )

    pants = (0.155, 0.225, 0.337)
    shoe = (0.86, 0.80, 0.67)
    hair = (0.145, 0.097, 0.085)
    skin = (0.77, 0.485, 0.32)
    shirt = colors[names.index("trunk")]
    for i, n in enumerate(names):
        if n.startswith(("thigh", "shin", "pelvis")):
            colors[i] = pants
        if n.startswith("shoe"):
            colors[i] = shoe
        if n.startswith(("head", "forearm", "hand")):
            colors[i] = skin
    attach("collar", "trunk", (0, 0.24, 0), (0.057, 0.09, 0.055), skin)
    attach("yoke", "trunk", (0, 0.177, 0), (0.177 * c.breadth, 0.067, 0.082), shirt)
    attach("waist", "trunk", (0, -0.11, 0), (0.13 * c.breadth, 0.114, 0.084), shirt)
    attach("hair", "head", (0, 0.059, -0.012), (0.094, 0.066, 0.093), hair)
    attach("nape", "head", (0, 0.01, -0.055), (0.084, 0.085, 0.047), hair)
    attach("nose", "head", (0, -0.01, 0.09), (0.012, 0.016, 0.013), skin)
    for side, k in [("l", 1), ("r", -1)]:
        attach(
            "eye_" + side,
            "head",
            (0.033 * k, 0.012, 0.086),
            (0.005, 0.008, 0.004),
            hair,
        )
        attach(
            "ear_" + side, "head", (0.088 * k, -0.008, 0), (0.012, 0.021, 0.015), skin
        )
        attach(
            "knee_" + side, "shin_" + side, (0, 0.164, 0), (0.05, 0.055, 0.051), pants
        )
        attach(
            "cuff_" + side,
            "upperarm_" + side,
            (0, -0.088 * c.arms, 0),
            (0.033, 0.055, 0.034),
            skin,
        )
        attach(
            "strap_" + side,
            "shoe_" + side,
            (0, 0.026, 0.017),
            (0.046, 0.025, 0.031),
            pants,
        )
    if c.movement == "desk":
        fixed("table", (0, 0.615, 0.54), (0.48, 0.025, 0.175), (0.62, 0.37, 0.24))
        for k in (-1, 1):
            fixed(
                "support" + str(k), (0.40 * k, 0.3, 0.54), (0.028, 0.30, 0.035), pants
            )
        fixed("keyboard", (0, 0.65, 0.48), (0.226, 0.009, 0.072), (0.25, 0.29, 0.335))
        fixed("display", (0, 0.797, 0.629), (0.225, 0.147, 0.013), (0.15, 0.19, 0.23))
    if c.passer:
        from .motion import run_motion

        p = replace(
            c,
            passer=False,
            movement="walk",
            rate=0.97,
            amplitude=17,
            scale=c.scale * 0.99,
            backend="mujoco",
            other_person=False,
            room="studio",
            variation=0.32,
            seed=c.seed + 1,
        )
        b = run_motion(p)
        from .scene import build_scene

        second = build_scene(p, b)
        right, up, back = s["basis"]
        forward = np.cross(right, [0, 1, 0])
        R = np.stack([-forward, [0, 1, 0], right], axis=1)
        offset = ((m["t"] - c.seconds * 0.51) * 1.12)[:, None] * right + 0.72 * forward
        for j in np.where(second["person"])[0]:
            name = second["names"][j]
            col = second["color"][j]
            if name.startswith(("upperarm", "trunk", "yoke", "waist")):
                col = (0.68, 0.29, 0.21)
            add(
                "passer_" + name,
                (second["pos"][:, j] @ R.T + offset) * 1.0,
                R @ second["rot"][:, j],
                second["size"][j],
                col,
                False,
            )
    s.update(
        names=np.array(names),
        rot=np.stack(rot, 1),
        pos=np.stack(pos, 1),
        person=np.array(person),
        color=np.array(colors),
        box=np.array(box),
        size=np.array(size),
    )
    return s
