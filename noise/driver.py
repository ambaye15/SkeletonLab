"""Smooth correlated changes to the movement command, before muscle activation."""

import numpy as np
from slr.targets import target
from dataclasses import replace

LEVELS = {"low": 0.50, "medium": 1.0, "high": 1.50}
OPTIONS = ["constant", "studio", "jitter"] + [
    s + "_" + k for k in LEVELS for s in ["independent", "coupled"]
]


def smooth_random(t, sigma, rng, shape):
    # Gaussian-process prior, unit marginal variance; derivatives remain finite.
    lag = np.subtract.outer(t, t)
    c = np.linalg.cholesky(np.exp(-0.5 * (lag / sigma) ** 2) + 1.0e-10 * np.eye(len(t)))
    return (c @ rng.normal(size=(len(t), int(np.prod(shape))))).reshape(
        (len(t),) + shape
    )


def command(c, names, h, style, draw):
    if style and style.startswith("kth_"):
        from motionlab.gesture import drive

        return drive(c, names, h, style, draw)
    if style in (None, "studio"):
        return target(c, names, h)
    assert style in OPTIONS
    if c.movement not in ("rock", "flap", "seated_flap", "both"):
        raise ValueError("Use flap, seated_flap, rock, or both")
    t, q = target(replace(c, variation=0.0), names, h)
    if style == "constant":
        return t, q
    rng = np.random.default_rng(draw)
    gate = np.clip(np.minimum(t, c.seconds - t) / c.seconds - 0.1, 0, 0.09) / 0.09
    gate = 0.5 * (1 - np.cos(np.pi * gate))
    if style == "jitter":
        for i, name in enumerate(names):
            if name.startswith(("shoulder", "elbow", "wrist", "spine", "neck")):
                size = 0.42 if name.startswith(("spine", "neck")) else 1.3
                q[:, i] += np.deg2rad(
                    size * gate * np.clip(rng.normal(size=len(t)), -2, 2)
                )
        return t, q
    family, level = style.split("_")
    g = LEVELS[level]
    shared, limb = (0.42, 0.42) if family == "coupled" else (0.0, 0.0)

    def process(sigma):
        u = smooth_random(t, sigma, rng, (1 + 3 + 12,))
        return (
            np.sqrt(shared) * u[:, 0, None, None]
            + np.sqrt(limb) * u[:, 1:4, None]
            + np.sqrt(1 - shared - limb) * u[:, 4:].reshape(len(t), 3, 4)
        )

    # 0 = trunk, 1 = left arm, 2 = right arm. Within each group, four joints.
    # Coherent changes to timing, excursion, and local rest pose have independent draws.
    warp = process(0.46)
    gain = process(0.58)
    phase = process(0.30)
    drift = process(0.34)
    instantaneous = c.rate * (1 + 0.19 * g * np.tanh(warp))
    base = 2 * np.pi * np.cumsum(instantaneous, axis=0) / c.fps
    excursion = c.amplitude * (1 + 0.33 * g * np.tanh(gain))

    def pulse(group, j, lag=0.0, mult=1.0):
        angle = mult * base[:, group, j] + lag + 0.32 * g * np.tanh(phase[:, group, j])
        return gate * excursion[:, group, j] * np.sin(angle)

    def put(n, y):
        q[:, names.index(n)] = np.deg2rad(y)

    def shift(group, j, size):
        return size * g * gate * np.tanh(drift[:, group, j])

    rock = c.movement in ("rock", "both")
    both = c.movement == "both"
    osc = pulse(0, 0) if rock else 0.0
    put(
        "spine.pitch",
        2 + 7 * rock + 1.2 * np.sin(1.79 * t) + osc + shift(0, 0, 1.5 if rock else 3.3),
    )
    put("spine.yaw", shift(0, 1, 4.0))
    put("spine.roll", shift(0, 2, 2.5))
    put("neck.pitch", 3 + shift(0, 3, 2.5) - (0.38 * pulse(0, 3, -0.25) if rock else 0))
    for k, side in enumerate(["l", "r"], 1):
        if c.movement == "rock":
            abd = 14 + shift(k, 0, 5.0)
            sh = 23 - 0.45 * pulse(k, 1, -0.22) + shift(k, 1, 4.0)
            elbow = 65 + 0.32 * pulse(k, 2, -0.45) + shift(k, 2, 6.0)
            wrist = shift(k, 3, 8.0)
        else:
            f = 1.73 if both else 1.0
            a = 0.72 if both else 1.0
            abd = 39 + a * pulse(k, 0, 0, f) + shift(k, 0, 4)
            sh = 14 + 0.37 * a * pulse(k, 1, 0, f) + shift(k, 1, 5)
            elbow = (
                60 + 0.76 * a * pulse(k, 2, 0 if both else -0.36, f) + shift(k, 2, 7)
            )
            wrist = 0.92 * a * pulse(k, 3, 0 if both else -0.75, f) + shift(k, 3, 8)
        put(f"shoulder_{side}.abduction", abd)
        put(f"shoulder_{side}.flexion", sh)
        put(f"elbow_{side}.flexion", elbow)
        put(f"wrist_{side}.flexion", wrist)
    return t, q
