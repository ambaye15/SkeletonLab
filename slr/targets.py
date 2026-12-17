"""Task presets. The oscillators drive joint references, never observed positions."""

import numpy as np

TASKS = (
    "rock",
    "flap",
    "seated_flap",
    "both",
    "hands",
    "walk",
    "desk",
    "reach",
    "wave",
    "turn",
    "idle",
)
SEATED = {"seated_flap", "rock", "both", "desk", "hands", "idle"}
PRIMARY = dict(
    rock="spine.pitch",
    flap="shoulder_l.abduction",
    seated_flap="shoulder_l.abduction",
    both="spine.pitch",
    hands="wrist_l.flexion",
    walk="hip_l.flexion",
    desk="elbow_l.flexion",
    reach="shoulder_r.flexion",
    wave="wrist_l.deviation",
    turn="neck.yaw",
    idle="spine.pitch",
)


def target(c, names, h):
    t = np.arange(round(c.seconds * c.fps)) / c.fps
    rng = np.random.default_rng(c.seed)

    def smooth():
        u = np.arange(-1, c.seconds + 1, 0.6)
        from scipy.interpolate import CubicSpline

        return CubicSpline(u, rng.normal(size=len(u)))(t)

    envelope = np.clip(np.minimum(t, c.seconds - t) / c.seconds - 0.1, 0, 0.09) / 0.09
    gate = 0.5 - 0.5 * np.cos(np.pi * envelope)
    r = c.variation
    omega = 2 * np.pi * c.rate * np.clip(1 + 0.07 * r * smooth(), 0.55, 1.6)
    phi = np.cumsum(omega) / c.fps
    amp = c.amplitude * np.clip(1 + 0.14 * r * smooth(), 0.55, 1.5)

    def beat(lag=0):
        return gate * amp * (np.sin(phi + lag) + r * 0.08 * np.sin(2 * phi + 0.4 + lag))

    d = {k: np.zeros(len(t)) for k in names}
    d["root.y"][:] = h
    m = c.movement
    seat = m in SEATED
    d["spine.pitch"] = 2 + 1.2 * np.sin(1.79 * t) + r * 0.45 * smooth()
    d["neck.pitch"] = 3 + r * 0.7 * smooth()
    d["spine.roll"] = r * 0.65 * smooth()
    if m in ("rock", "both"):
        d["spine.pitch"] += 7 + beat()
        d["neck.pitch"] += -0.38 * beat(-0.25)
        d["spine.yaw"] = r * 0.12 * beat(0.6)
    if m == "walk":
        d["root.x"] = 0.026 * c.scale * gate * np.sin(phi - 0.35)
        d["spine.yaw"] = 0.30 * beat(0.2)
    if m == "turn":
        d["neck.yaw"] = beat()
        d["spine.yaw"] = 0.35 * beat(-0.43)
    if m == "reach":
        reach = gate * np.sin(np.clip((t / c.seconds - 0.17) / 0.65, 0, 1) * np.pi) ** 2
        d["spine.pitch"] += 12 * reach
        d["spine.yaw"] = 12 * reach
    for side, k in [("l", 1), ("r", -1)]:
        lag = 0 if k == 1 else r * (0.21 * rng.normal() + 0.07 * smooth())
        a = 1 if k == 1 else np.clip(1 + r * 0.17 * rng.normal(), 0.6, 1.4)
        v = beat(lag) * a
        abd = 14 + r * smooth()
        sh = 8 + r * smooth()
        elbow = 16 + r * smooth()
        wrist = r * smooth()
        hip, knee = (68, 68) if seat else (2, 4)
        if m in ("flap", "both", "seated_flap"):
            if m == "both":
                v = 0.72 * a * gate * amp * np.sin(1.73 * phi + lag)
            abd = 39 + v
            sh = 14 + 0.37 * v
            elbow = 60 + 0.76 * (v if m == "both" else a * beat(lag - 0.36))
            wrist = 0.92 * (v if m == "both" else a * beat(lag - 0.75))
        elif m in ("rock", "idle"):
            sh = 23 - (0.45 * beat(-0.22) if m == "rock" else 0)
            elbow = 65 + (0.32 * beat(-0.45) if m == "rock" else 0)
        elif m == "hands":
            abd, sh, elbow, wrist = 17, 26, 83, 1.3 * v
        elif m == "walk":
            swing = np.maximum(k * np.sin(phi), 0) ** 2 * gate
            hip = 2 + 1.30 * c.amplitude * swing
            knee = 4 + 2.35 * c.amplitude * swing
            sh = 5 - 0.7 * k * beat()
            elbow = 25 + 0.25 * k * beat(0.45)
        elif m == "desk":
            abd = 8
            sh = 24 + 0.15 * k * beat()
            elbow = 64 + 0.25 * k * beat(-0.8)
            wrist = -5 + 0.38 * k * beat(-1)
            d["neck.pitch"] = 14 + 0.7 * smooth()
        elif m == "reach" and k < 0:
            sh = 8 + 76 * reach
            elbow = 20 - 13 * reach + 20 * np.sin(np.pi * reach)
            abd = 14 - 6 * reach
        elif m == "wave" and k > 0:
            abd, sh, elbow, wrist = 85 + 0.35 * v, 12, 80, 6
            d["wrist_l.deviation"] = v
        for joint, x in [
            ("shoulder_%.abduction", abd),
            ("shoulder_%.flexion", sh),
            ("elbow_%.flexion", elbow),
            ("wrist_%.flexion", wrist),
            ("hip_%.flexion", hip),
            ("knee_%.flexion", knee),
        ]:
            d[joint.replace("%", side)] = x
    q = np.stack([np.broadcast_to(d[n], t.shape) for n in names], axis=1)
    q[:, 3:] = np.deg2rad(q[:, 3:])
    return t, q
