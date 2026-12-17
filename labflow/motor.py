"""Smooth cycle variability with transient changes in posture, drive and phase coupling."""

import numpy as np
from scipy.interpolate import CubicSpline
from dataclasses import replace

STYLES = ["bio_exchange", "bio_settle"]


def drive_v2(c, names, h, style, draw):
    from robust.control import drive, gate, EXTRA

    if c.movement == "both":
        t, q = drive_v2(replace(c, movement="rock"), names, h, style, draw)
        _, a = drive_v2(
            replace(
                c,
                movement="flap",
                rate=c.rate * np.random.default_rng(draw).uniform(1.6, 2.05),
                amplitude=1.42 * c.amplitude,
            ),
            names,
            h,
            style,
            draw,
        )
        for j, n in enumerate([*names, *EXTRA]):
            if n.startswith(("shoulder", "elbow", "wrist")):
                q[:, j] = a[:, j]
        return t, q
    rock = c.movement == "rock"
    settle = style == "bio_settle"
    t, q = drive(c, names, h, "bio_guarded" if rock else "bio_balance", draw)
    ids = list(names) + EXTRA
    G = gate(t, c.seconds)
    rng = np.random.default_rng(draw + 471821)

    # Short and long smooth changes in angular velocity. A Kuramoto pair with
    # attractive coupling and a preferred relative phase. Integration in seconds.
    def fluctuations(tau):
        w = rng.normal(0, 1 / tau, 15)
        return np.tanh(np.sin(t[:, None] * w + rng.uniform(0, 6.283, 15)).sum(1) / 2.5)

    u = fluctuations(0.28)
    a = fluctuations(0.45)
    common = 2 * np.pi * c.rate * (1 + 0.215 * u)
    phase = np.r_[
        0, np.cumsum(0.5 * (common[1:] + common[:-1]) * np.diff(t))
    ] + rng.uniform(-np.pi, np.pi)
    dist = rng.uniform(0.18, 0.86) * rng.choice([-1, 1])
    omega = common[:, None] * (
        1 + 0.16 * np.stack([fluctuations(0.21), fluctuations(0.23)], 1)
    )
    z = np.empty_like(omega)
    z[0] = phase[0] + np.array([dist / 2, -dist / 2])
    for i, dt in enumerate(np.diff(t)):
        tau = (1.1 + 0.75 * a[i]) * np.sin(z[i, 0] - z[i, 1] - dist)
        z[i + 1] = z[i] + dt * (omega[i] + [-tau, tau])

    def put(key, s):
        q[:, ids.index(key)] = np.deg2rad(s)

    def wave(x):
        return np.sin(x) + 0.095 * np.sin(2 * x + 0.49)

    # Small thorax shifts occur during arm movements too.
    drift = fluctuations(0.48)
    front = fluctuations(0.35)
    breath = np.sin(2 * np.pi * rng.uniform(0.2, 0.32) * t + rng.uniform(-np.pi, np.pi))
    if not rock:
        put(
            "spine.pitch",
            4 + 0.72 * breath + G * (4.6 * front + 1.3 * wave(phase - 0.28)),
        )
        put("spine.yaw", G * (7.2 * drift + 2.5 * wave(phase - 0.54)))
        put("spine.roll", G * (4 * fluctuations(0.45) + 1.48 * wave(phase)))
    else:
        p = c.amplitude * G * (1.11 + 0.23 * a) * wave(phase)
        put("spine.pitch", 11 + 0.6 * breath + p + G * 2.7 * front)
        put("spine.roll", G * (3.4 * fluctuations(0.43) + 2.9 * wave(phase + 0.31)))
        put("spine.yaw", G * (5.4 * drift + 4.1 * wave(phase - 0.53)))
        put("neck.pitch", 4 - 0.42 * np.roll(p, round(0.089 * c.fps)) + 2.3 * drift)
    put("neck.yaw", -3 * drift + G * 4.8 * fluctuations(0.36))
    put("neck.roll", -2.5 * front)
    # Bound reference acceleration before passing the signal to the muscle controller.
    for axis, rest, cap in [
        ("pitch", 11 if rock else 4, 685 if rock else 310),
        ("roll", 0, 199),
        ("yaw", 0, 300),
    ]:
        j = ids.index("spine." + axis)
        y = q[:, j] - np.deg2rad(rest)
        peak = np.max(abs(CubicSpline(t, y, bc_type="clamped")(t, 2)))
        q[:, j] = np.deg2rad(rest) + y * min(1, np.deg2rad(cap) / max(peak, 1e-8))
    dominance = rng.uniform(-0.23, 0.23)
    centers = np.arange(1.18, c.seconds - 0.47, 1.41)
    centers += rng.uniform(-0.28, 0.28, len(centers))
    for j, side in enumerate(["l", "r"]):
        s = 1 - 2 * j
        # Activity attenuates, a multijoint postural adjustment follows.
        times = centers + rng.normal(0, 0.24, len(centers))
        width = rng.uniform(0.19, 0.39, len(times))
        pulse = np.exp(-0.5 * ((t[:, None] - times) / width) ** 2)
        relax = np.prod(1 - pulse * rng.uniform(0.48, 0.95, len(times)), axis=1)
        drift2 = np.exp(
            -0.5 * ((t[:, None] - times - 0.15) / (0.09 + width)) ** 2
        ) @ rng.uniform(-1, 1, len(times))
        A = (
            G
            * (1 + s * dominance + 0.23 * a + 0.16 * fluctuations(0.29))
            * (relax if settle else 0.64 + 0.36 * relax)
        )
        f = fluctuations(0.25)
        g = fluctuations(0.39)
        B = G * (0.74 * f + 0.65 * drift2)
        F = G * g
        ang = z[:, j]
        r = c.amplitude * A
        if not rock:
            abd = 16 + 4 * B + 3 * F + 0.39 * r * wave(ang)
            sh = 10 + 6.4 * B - 3.3 * F + 0.24 * r * wave(ang - 0.30)
            el = 107 + 12 * B + 5.8 * F + 0.65 * r * wave(ang - 0.51)
            tw = 14 + 7 * F - 4 * B + 0.36 * r * wave(ang - 0.68)
            wr = 6 * B + 1.18 * r * wave(ang - 1.03)
            pr = 16 + 8 * F + 0.74 * r * wave(ang - 0.8)
            dev = 4 * F + 0.39 * r * wave(ang - 0.35)
        else:
            abd = 14 + 5.5 * B + 3 * F + 0.19 * r * wave(ang)
            sh = 14 + 6.2 * B - 3 * F - 0.49 * p
            el = 87 + 11 * F + 6 * B + 0.57 * r * wave(ang - 0.54)
            tw = 10 + 6.5 * F - 5 * B + 0.2 * p
            wr = -4 + 6 * B + 0.42 * r * wave(ang - 0.96)
            pr = 18 + 10 * F + 0.55 * r * wave(ang - 0.8)
            dev = 4 * B + 0.19 * r * wave(ang)
        for name, angle in [
            ("shoulder_%.abduction", abd),
            ("shoulder_%.flexion", sh),
            ("shoulder_%.twist", tw),
            ("elbow_%.flexion", el),
            ("elbow_%.pronation", pr),
            ("wrist_%.flexion", wr),
            ("wrist_%.deviation", dev),
        ]:
            put(name.replace("%", side), angle)
    return t, q
