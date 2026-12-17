"""Correlated movement in physical time. The rig adds four long-axis rotations."""

from xml.etree.ElementTree import Element
from slr.targets import target
from dataclasses import replace
import numpy as np

EXTRA = [
    "shoulder_l.twist",
    "shoulder_r.twist",
    "elbow_l.pronation",
    "elbow_r.pronation",
]


def augment(xml):
    for side, k in [("l", 1), ("r", -1)]:
        for link, joint, i, r, a in [
            ("upperarm", "shoulder", 2, 65, ".012"),
            ("forearm", "elbow", 1, 80, ".006"),
        ]:
            body = xml.find(f".//body[@name='{link}_{side}']")
            attr = "twist" if link == "upperarm" else "pronation"
            body.insert(
                i,
                Element(
                    "joint",
                    name=joint + "_" + side + "." + attr,
                    axis=f"0 {-k} 0",
                    armature=a,
                    range=f"-{r} {r}",
                ),
            )
    # Enable forearm / hand contacts against trunk, head and opposite distal arm.
    # The remaining same-body geometry pairs keep the original collision exclusions.
    for g in xml.iter("geom"):
        name = g.get("name", "")
        if name in ("trunk", "head", "pelvis"):
            g.set("contype", "6")
        if name.startswith(("forearm_", "hand_")):
            left = name.endswith("_l")
            g.set("contype", str(2 + (8 if left else 16)))
            g.set("conaffinity", str(1 + 4 + (16 if left else 8)))
            g.set("solref", ".012 1")


def gate(t, d):
    v = np.clip((np.minimum(t, d - t) - 0.23) / 0.80, 0, 1)
    return v**3 * (10 + v * (-15 + 6 * v))


def drive(c, names, h, style, draw):
    from labflow.motor import STYLES, drive_v2

    if style in STYLES:
        return drive_v2(c, names, h, style, draw)
    if c.movement == "both":
        t, body = drive(replace(c, movement="rock"), names, h, "bio_guarded", draw)
        beat = np.random.default_rng(221149 + draw)
        ratio = beat.uniform(1.55, 2.00)
        offsets = draw if style == "bio_linked" else draw + 42010
        _, arms = drive(
            replace(
                c, movement="flap", rate=c.rate * ratio, amplitude=1.40 * c.amplitude
            ),
            names,
            h,
            "bio_folded",
            offsets,
        )
        for j, n in enumerate(list(names) + EXTRA):
            if n.startswith(("shoulder", "elbow", "wrist")):
                body[:, j] = arms[:, j]
        return t, body
    if style == "bio_burst":
        # Intermittency operates on target angles before dynamics. The trunk keeps its original drive.
        t, q = drive(c, names, h, "bio_free", draw)
        rng = np.random.default_rng(674939 + draw)
        centers = np.arange(0.7, c.seconds + 0.7, 1.35) + rng.uniform(
            -0.36, 0.36, len(np.arange(0.7, c.seconds + 0.7, 1.35))
        )
        for side in ("l", "r"):
            offset = rng.uniform(-0.32, 0.32, len(centers))
            width = rng.uniform(0.14, 0.33, len(centers))
            depth = rng.uniform(0.45, 0.92, len(centers))
            a = np.prod(
                1
                - depth * np.exp(-0.5 * ((t[:, None] - centers - offset) / width) ** 2),
                axis=1,
            )
            # A smooth slow posture term moves the mean even during a period of attenuation.
            f = rng.uniform(0.28, 0.54)
            phase = rng.uniform(0, 2 * np.pi)
            for j, n in enumerate(list(names) + EXTRA):
                if not n.startswith(
                    ("shoulder_" + side, "elbow_" + side, "wrist_" + side)
                ):
                    continue
                delta = np.deg2rad(2.9 if n.startswith("shoulder") else 5.5)
                drift = delta * np.sin(2 * np.pi * f * t + phase + rng.normal(0, 0.66))
                center = np.median(q[:, j])
                q[:, j] += gate(t, c.seconds) * ((a - 1) * (q[:, j] - center) + drift)
        return t, q
    if style == "bio_free":
        # Two independently drifting arm drives, smooth start and stop, restrained whole-body component.
        rock = c.movement == "rock"
        t, q = drive(c, names, h, "bio_guarded" if rock else "bio_folded", draw)
        _, other = drive(
            c, names, h, "bio_guarded" if rock else "bio_balance", draw + 374
        )
        G = gate(t, c.seconds)
        rng = np.random.default_rng(draw + 237121)
        for j, n in enumerate(list(names) + EXTRA):
            if n.startswith(("shoulder_", "elbow_", "wrist_")):
                if "_r." in n:
                    q[:, j] = other[:, j]
                delta = 3.6 if n.startswith("shoulder") else 5.3
                y = rng.uniform(0.42, 0.87)
                phi = rng.uniform(-np.pi, np.pi)
                q[:, j] += np.deg2rad(delta * G * np.sin(2 * np.pi * y * t + phi))
        return t, q
    label = style.removeprefix("bio_")
    guarded = label == "guarded"
    if guarded:
        label = "quiet"
    t, nominal = target(replace(c, variation=0.0), names, h)
    q = np.column_stack([nominal, np.zeros((len(t), 4))])
    names = list(names) + EXTRA
    # Bounded random Fourier functions of physical time, with a common drive and two limb drives.
    rng = np.random.default_rng(38663 + draw)

    def process(tau):
        f = rng.normal(0, 1 / tau, (1, 20))
        w = t[:, None] * f
        return np.tanh(
            (
                np.sin(w) @ rng.normal(size=(20, 3))
                + np.cos(w) @ rng.normal(size=(20, 3))
            )
            / np.sqrt(20)
        )

    def put(n, v):
        q[:, names.index(n)] = np.deg2rad(v)

    G = gate(t, c.seconds)
    warp, gain, phase, posture, sway = [
        process(u) for u in (0.41, 0.49, 0.31, 0.69, 0.82)
    ]
    omega = 2 * np.pi * c.rate * (1 + 0.145 * warp[:, 0])
    clock = (np.cumsum(omega) - omega / 2) / c.fps + rng.uniform(0, 2 * np.pi)
    envelope = G * (1 + 0.235 * gain[:, 0])

    # A weak second harmonic changes the upstroke and downstroke durations.
    def wave(x):
        return np.sin(x) + 0.102 * np.sin(2 * x + 0.63)

    rock = c.movement == "rock"
    dynamic = label in ("balance", "quiet")
    p = envelope * wave(clock)
    lead = rng.uniform(0.2, 0.65)
    rest = rng.uniform(-1.2, 1.2)
    if rock:
        put(
            "spine.pitch",
            10
            + rest
            + 1.1 * np.sin(1.50 * t)
            + c.amplitude * p
            + G * 1.3 * posture[:, 0],
        )
        put(
            "neck.pitch",
            5
            - 0.48 * c.amplitude * envelope * wave(clock - lead)
            + 1.35 * posture[:, 2],
        )
        put("spine.yaw", G * (3.6 * sway[:, 1] + 2.1 * wave(clock - 0.48)))
        put("spine.roll", G * (1.8 * sway[:, 2] + 1.65 * wave(clock + 0.10)))
    else:
        put(
            "spine.pitch",
            3 + rest + 1.1 * np.sin(1.67 * t) + G * (2.7 * posture[:, 0] + 0.72 * p),
        )
        put("neck.pitch", 4 + 1.8 * posture[:, 1] - 0.5 * p)
        put("spine.yaw", G * (4.5 * sway[:, 1] + 0.9 * wave(clock - 0.1)))
        put("spine.roll", G * (2.7 * sway[:, 2] + 0.65 * p))
    put("neck.yaw", 3.5 * posture[:, 0] - 1.4 * sway[:, 1])
    put("neck.roll", -1.2 * sway[:, 2])
    if dynamic:
        # Break the fixed posture / time pattern. Avoid using movement from an individual.
        if rock:
            p = (1.115 if label == "balance" else 0.98) * p
            put("spine.pitch", 11.5 + rest + c.amplitude * p + G * 1.5 * posture[:, 0])
            put("spine.roll", G * (4 * sway[:, 2] + 3.4 * wave(clock + 0.21)))
            put("spine.yaw", G * (4 * sway[:, 0] + 5.5 * wave(clock - 0.54)))
        else:
            put("spine.roll", G * (3.8 * sway[:, 2] + 1.8 * wave(clock + 0.32)))
            put("spine.yaw", G * (5 * sway[:, 0] + 2.4 * wave(clock - 0.76)))
        put("neck.roll", -1.8 * sway[:, 2] - 0.8 * p)
        put("neck.yaw", -3 * sway[:, 0] - 1.4 * p)
    lag = rng.normal(0, 0.53 if dynamic else 0.34)
    dom = rng.choice([1, -1]) * rng.uniform(0.02, 0.22)
    for j, (side, sign) in enumerate([("l", 1), ("r", -1)], 1):
        angle = clock + sign * lag / 2 + 0.19 * phase[:, j]
        amp = envelope * (1 + sign * dom + 0.155 * gain[:, j])
        d = posture[:, j]
        r = sway[:, j]
        if not rock:
            # Shoulder, elbow, axial rotation, wrist. The rest configurations differ.
            abd0, sh0, el0, tw0, az, ez, wr = {
                "folded": (16, 10, 111, 14, 0.33, 0.58, 1.25),
                "distal": (12, 4, 122, 8, 0.18, 0.26, 1.5),
                "open": (23, 10, 79, 19, 0.51, 0.61, 1.05),
                "balance": (14, 9, 108, 8, 0.36, 0.68, 1.08),
                "quiet": (11, 4, 104, 16, 0.22, 0.32, 0.8),
            }[label]
            z = c.amplitude * amp
            abd = abd0 + az * z * wave(angle) + 3.2 * d
            sh = sh0 + 0.22 * z * wave(angle - 0.32) + 3 * r
            elbow = el0 + ez * z * wave(angle - 0.51) + 5.2 * d
            twist = tw0 + 0.32 * z * wave(angle - 0.69) + 4.3 * r
            roll = 15 + 0.68 * z * wave(angle - 0.97) + 7 * d
            wrist = wr * z * wave(angle - 1.12) + 5 * r
            dev = 0.44 * z * wave(angle - 0.24)
        else:
            abd0, sh0, el0, tw0, comp = {
                "folded": (17, 8, 82, 18, 0.80),
                "distal": (15, 0, 69, 11, 0.38),
                "open": (18, 16, 59, 8, 1.09),
                "balance": (15, 14, 72, 12, 0.48),
                "quiet": (11, 15, 80, 8, 0.33),
            }[label]
            osc = c.amplitude * amp * wave(angle - 0.30)
            abd = abd0 + 0.12 * osc + 3.8 * d
            sh = sh0 - comp * osc + 4 * r
            elbow = el0 + 0.32 * c.amplitude * amp * wave(angle - 0.82) + 4.2 * d
            twist = tw0 + 5 * r + 0.18 * osc
            roll = 20 + 7 * d + 4 * amp * wave(angle - 0.71)
            wrist = -4 + 0.28 * osc + 6 * d
            dev = 4 * r
        if dynamic:
            # A separate small slow movement of each arm rides on the common rhythm.
            cue = G * np.sin(
                2 * np.pi * rng.uniform(0.37, 0.87) * t + rng.uniform(-np.pi, np.pi)
            )
            abd += 1.8 * cue
            sh += 2.6 * cue
            elbow += 4.5 * cue
            twist += 3.5 * cue
            if rock:
                sh += 0.21 * sign * osc + 1.8 * phase[:, j]
                elbow += 2.8 * phase[:, j]
                dev += 4.5 * cue
        for name, y in [
            ("shoulder_%.abduction", abd),
            ("shoulder_%.flexion", sh),
            ("shoulder_%.twist", twist),
            ("elbow_%.flexion", elbow),
            ("elbow_%.pronation", roll),
            ("wrist_%.flexion", wrist),
            ("wrist_%.deviation", dev),
        ]:
            put(name.replace("%", side), y)
    if guarded:
        # The extrema of a cubic spline's second derivative occur at knots.
        from scipy.interpolate import CubicSpline

        for dof, neutral, cap in [
            ("pitch", 11.0, 680),
            ("roll", 0.0, 145),
            ("yaw", 0.0, 230),
        ]:
            i = names.index("spine." + dof)
            d = q[:, i] - np.deg2rad(neutral)
            acc = CubicSpline(t, d, bc_type="clamped")(t, 2)
            q[:, i] = np.deg2rad(neutral) + d * min(
                1.0, np.deg2rad(cap) / max(1.0e-12, np.abs(acc).max())
            )
    return t, q
