"""Five-second upper-body commands in degrees for the extended standing and seated rig.

These are designed movement examples. The arm poses use the rig's nominal limb
lengths. Hand and face actions show approaches, with no imposed contact force.
"""

import numpy as np

TASKS = {
    "wave": (
        "Wave hello",
        "Communication",
        "stand",
        "Lift one hand, wave at the elbow and wrist, then lower it.",
    ),
    "point": (
        "Indicate a direction",
        "Communication",
        "stand",
        "Turn toward one side and extend an arm in that direction.",
    ),
    "nod": (
        "Nod in agreement",
        "Communication",
        "sit",
        "Dip the head twice and give a smaller follow-up nod.",
    ),
    "shake_head": (
        "Shake head no",
        "Communication",
        "sit",
        "Turn the head from side to side with a diminishing sweep.",
    ),
    "look_around": (
        "Look around",
        "Communication",
        "stand",
        "Scan both sides with the head leading the torso.",
    ),
    "shrug": (
        "Palms-up shrug",
        "Communication",
        "stand",
        "Turn both palms up and tilt the head in a questioning gesture.",
    ),
    "clap": (
        "Applaud",
        "Communication",
        "stand",
        "Bring the hands together in a short series of clapping motions.",
    ),
    "explain": (
        "Explain with both hands",
        "Communication",
        "sit",
        "Alternate hand gestures and open both hands to emphasize a point.",
    ),
    "beckon": (
        "Beckon",
        "Communication",
        "stand",
        "Reach with one palm up and draw the hand inward twice.",
    ),
    "stop_signal": (
        "Signal stop",
        "Communication",
        "stand",
        "Raise one palm forward and hold it out briefly.",
    ),
    "rub_hands": (
        "Rub hands together",
        "Self-care",
        "stand",
        "Bring the palms close and slide them past one another.",
    ),
    "scratch_head": (
        "Scratch the side of the head",
        "Self-care",
        "stand",
        "Raise the hand toward the hairline for two short bouts of scratching.",
    ),
    "touch_cheek": (
        "Hand to cheek",
        "Self-care",
        "sit",
        "Bring one hand alongside the cheek and incline the head toward it.",
    ),
    "cover_yawn": (
        "Cover a yawn",
        "Self-care",
        "sit",
        "Tilt the head back and bring a hand in front of the mouth.",
    ),
    "wipe_brow": (
        "Wipe the brow",
        "Self-care",
        "stand",
        "Sweep one hand across the forehead and back toward the temple.",
    ),
    "overhead_stretch": (
        "Reach overhead",
        "Stretching",
        "stand",
        "Lift both arms above the head and lengthen the reach before lowering.",
    ),
    "side_stretch": (
        "Side stretch",
        "Stretching",
        "stand",
        "Lift one arm and lean away from it, then straighten before lowering.",
    ),
    "shoulder_circles": (
        "Small arm circles",
        "Stretching",
        "stand",
        "Extend both arms out to the sides and trace small circles.",
    ),
    "quiet_sit": (
        "Sit quietly",
        "Quiet posture",
        "sit",
        "Settle the forearms toward the lap and briefly glance down.",
    ),
    "quiet_stand": (
        "Stand quietly",
        "Quiet posture",
        "stand",
        "Make small postural adjustments and a brief sideways glance.",
    ),
}


def _ease(x):
    """Quintic rise with zero endpoint velocity and acceleration."""
    u = np.clip(x, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def targets(name, t, seed, side, *, arms=1.0, breadth=1.0):
    """Return joint-angle commands for time in seconds and dominant side l or r."""
    if side not in ("l", "r"):
        raise ValueError("side must be 'l' or 'r'")
    seated = TASKS[name][2] == "sit"
    other = "r" if side == "l" else "l"
    mirror = 1 if side == "l" else -1
    rng = np.random.default_rng(seed)
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError("Expected a one-dimensional array of finite times")
    # Draw for the whole take so evaluating a subinterval gives the same poses.
    t = 2.5 + (t - 2.5) * rng.uniform(0.976, 1.024) + rng.uniform(-0.045, 0.045)
    gain = rng.uniform(0.93, 1.06)
    tempo = rng.uniform(0.97, 1.03)
    lag = rng.uniform(0.045, 0.105)
    phase = rng.uniform(-0.2, 0.2)
    rest = (14, 18, 0, 44, 0, 0, 0) if seated else (12, 6, 0, 18, 0, 0, 0)
    # Approximate the extra medial reach needed to keep the palms near
    # midline. Shoulder offsets scale with breadth and the two arm segments
    # scale with arms. Local shoulder twist moves the palm 3–4 mm/degree.
    reach_offset = (0.15 * (breadth - 1) - 0.106 * (arms - 1)) / arms
    # Keep the hand outside the face when shoulder clearance or reach shrinks.
    narrow = min(0.0, breadth - 1)
    short = min(0.0, arms - 1)
    out = {}

    def gate(a, b, c, d, delay=0.0):
        u = t - delay
        return _ease((u - a) / (b - a)) * _ease((d - u) / (d - c))

    def rhythm(hz, start=1.0, offset=0.0):
        u = t - start
        # Smooth changes of instantaneous rate prevent identical repeated cycles.
        return np.sin(
            2 * np.pi * hz * tempo * u + 0.12 * np.sin(4.2 * u) + phase + offset
        )

    def arm(s, amount, posture):
        # Positive abduction is outward on both sides. Positive shoulder twist
        # brings a flexed elbow's forearm across the body. Angles are absolute.
        keys = (
            f"shoulder_{s}.abduction",
            f"shoulder_{s}.flexion",
            f"shoulder_{s}.twist",
            f"elbow_{s}.flexion",
            f"elbow_{s}.pronation",
            f"wrist_{s}.deviation",
            f"wrist_{s}.flexion",
        )
        for key, home, target in zip(keys, rest, posture, strict=True):
            out[key] = home + amount * (target - home)

    def head(pitch=0.0, yaw=0.0, roll=0.0):
        out["neck.pitch"] = 2 + pitch
        out["neck.yaw"] = mirror * yaw
        out["neck.roll"] = mirror * roll

    def body(pitch=0.0, yaw=0.0, roll=0.0):
        out["spine.pitch"] = (4 if seated else 2) + pitch
        out["spine.yaw"] = mirror * yaw
        out["spine.roll"] = mirror * roll

    # Slight changes in the free arm, independent of the active gesture.
    active = gate(0.24, 1.29, 3.72, 4.74)
    arm(
        other,
        active,
        (
            rest[0] + 0.8 * gain,
            rest[1] - 1.8,
            1.5,
            rest[3] + 2 * rhythm(0.35),
            2,
            1,
            -2,
        ),
    )
    arm(side, active, rest)

    if name == "wave":
        lift = gate(0.32, 1.26, 3.63, 4.67)
        sweep = gate(1.05, 1.47, 3.24, 3.82) * gain
        beat = sweep * rhythm(1.37, 1.32)
        follow = sweep * rhythm(1.37, 1.32, -0.53)
        arm(
            side,
            lift,
            (
                75 + 2.2 * beat,
                25 - 2 * beat,
                -57,
                96 + 15 * beat,
                28 + 3 * follow,
                19 + 6 * follow,
                4 + 18 * follow,
            ),
        )
        head(-2 * lift, 7 * active, 3 * lift)
        body(yaw=4 * lift, roll=1.8 * lift)
    elif name == "point":
        reach = gate(0.68, 1.63, 3.46, 4.55)
        bend = gate(0.44, 0.98, 1.15, 1.66) + 0.63 * gate(3.38, 3.85, 3.95, 4.49)
        emphasize = gate(1.92, 2.22, 2.38, 2.78)
        arm(side, reach, (19, 81 + 3 * emphasize, -20, 13 - 4 * emphasize, 14, 0, -5))
        out[f"elbow_{side}.flexion"] += 29 * bend
        head(-2 * reach, 16 * gate(0.27, 0.93, 3.17, 4.09), -2 * reach)
        body(3 * reach, 12 * gate(0.48, 1.45, 3.61, 4.61), 1.3 * reach)
    elif name == "nod":

        def dips(delay):
            return (
                gate(0.46, 0.84, 0.90, 1.33, delay)
                + 0.78 * gate(1.27, 1.62, 1.67, 2.10, delay)
                + 0.61 * gate(2.91, 3.33, 3.42, 3.92, delay)
            )

        head(gain * (16 * dips(0) - 2.5 * active), -3 * active, 2 * active)
        body(2.3 * dips(0.09))
    elif name == "shake_head":
        env = gate(0.42, 0.96, 2.91, 3.92) * (1 - 0.42 * _ease((t - 1.32) / 2))
        head(
            -2 * active,
            24 * gain * env * rhythm(1.04, 0.69),
            2.2 * env * rhythm(1.04, 0.69, -0.72),
        )
        body(yaw=2.8 * env * rhythm(1.04, 0.69, -0.85))
    elif name == "look_around":

        def glance(delay):
            return gate(0.32, 1.04, 1.69, 2.38, delay) - 0.91 * gate(
                1.86, 2.58, 3.61, 4.36, delay
            )

        head(4 * gate(2.5, 2.98, 3.45, 4.1), 40 * gain * glance(0), -3 * glance(0.08))
        body(yaw=13 * glance(0.21), roll=-1.5 * glance(0.23))
    elif name == "shrug":
        for j, s in enumerate((side, other)):
            up = gate(0.46, 1.39, 2.64, 3.76, lag * j)
            accent = gate(0.89, 1.46, 1.74, 2.75, lag * j)
            arm(
                s,
                up,
                (
                    12 + 7 * accent,
                    19 + 4 * accent,
                    -43 + 4 * j,
                    87 + 13 * accent,
                    -65,
                    10 + 4 * accent,
                    -5,
                ),
            )
        head(-4 * active, 5 * active, -11 * gain * gate(0.77, 1.53, 2.58, 3.51))
        body(-3 * gate(0.54, 1.54, 2.1, 3.54))
    elif name == "clap":
        lift = gate(0.25, 1.11, 3.73, 4.62)
        # Bring nominal palm centres to about 8 cm separation. The hands
        # approach each other without a constraint or a forced collision.
        env = gate(0.92, 1.25, 3.36, 3.78)
        close = env * (0.5 + 0.5 * rhythm(1.93, 1.18))
        for s in (side, other):
            arm(
                s,
                lift,
                (
                    22.2 - 13.8 * close,
                    43.8 + 7.9 * close,
                    -0.8 + (30.8 + reach_offset / 0.0037) * close,
                    81.2 - 1.8 * close,
                    -17 - 0.4 * close,
                    10.9 + 18.9 * close,
                    -3.7 + 0.3 * close,
                ),
            )
        head(4 * lift, 2 * active, -2 * active)
        body(2 * lift + 0.75 * env * rhythm(0.91))
    elif name == "explain":
        for j, s in enumerate((side, other)):
            up = gate(0.29, 1.14, 3.77, 4.77, 0.14 * j)
            beat = gate(0.92, 1.32, 1.46, 1.91, 0.69 * j) + 0.65 * gate(
                2.61, 2.99, 3.14, 3.61, lag * j
            )
            open_hands = gate(2.37, 3.14, 3.45, 4.12)
            arm(
                s,
                up,
                (
                    12 + 7 * open_hands,
                    26 + 12 * beat,
                    -9 - 16 * open_hands,
                    72 + 14 * beat + 4 * j,
                    -38 - 20 * open_hands,
                    6 + 8 * beat,
                    2 - 8 * beat,
                ),
            )
        head(6 * gate(2.69, 3.12, 3.24, 3.69), 5 * active, -4 * active)
        body(4 * active, 5 * active * rhythm(0.44, 0.62))
    elif name == "beckon":
        lift = gate(0.41, 1.31, 3.69, 4.59)
        pull = gate(1.31, 1.78, 1.86, 2.32) + 0.91 * gate(2.39, 2.85, 2.94, 3.49)
        arm(
            side,
            lift,
            (
                7,
                60 - 12 * pull,
                -18 + 8 * pull,
                52 + 51 * pull,
                -68,
                4 + 20 * pull,
                -9 + 16 * pull,
            ),
        )
        head(5 * pull, 8 * active, -3 * active)
        body(3 * lift - 2 * pull, 5 * lift)
    elif name == "stop_signal":
        lift = gate(0.34, 1.27, 3.46, 4.49)
        push = gate(0.8, 1.43, 2.94, 3.69)
        arm(side, lift, (68, 67 + 7 * push, -35, 59 - 31 * push, 3, 34, 24 + 13 * push))
        head(-3 * lift, 5 * lift, 1.5 * lift)
        body(-3 * lift, -4 * lift, 1.6 * lift)
    elif name == "rub_hands":
        up = gate(0.37, 1.19, 3.75, 4.63)
        friction = gate(1.06, 1.52, 3.42, 3.84)
        slide = 0.88 * friction * gain * rhythm(2.12, 1.3)
        for j, s in enumerate((side, other)):
            a = (1 - 2 * j) * slide
            arm(
                s,
                up,
                (
                    9.45 - 0.35 * a,
                    30.65 + 7.95 * a,
                    39.2 + 0.7 * a + reach_offset / 0.0034,
                    78.55 - 8.45 * a,
                    -23.75 - 3.45 * a,
                    37.75 - 0.25 * a,
                    1.4 + 0.3 * a,
                ),
            )
        head(12 * up, 4 * up, -2 * up)
        body(4 * up)
    elif name == "scratch_head":
        up = gate(0.28, 1.54, 3.56, 4.79)
        scratch = gate(1.51, 1.74, 2.31, 2.51) + gate(2.63, 2.81, 3.29, 3.55)
        flick = scratch * gain * rhythm(2.6, 1.62)
        arm(
            side,
            up,
            (
                -9,
                109 + 1.8 * flick,
                9 + 42 * narrow + 9 * short,
                122 + 20 * short + 1.4 * flick,
                -27,
                -20 + 7 * flick,
                -32 - 6 * flick,
            ),
        )
        head(5 * up, -6 * up, -5 * up)
        body(2 * up, 2 * up, 2 * up)
    elif name == "touch_cheek":
        up = gate(0.37, 1.56, 3.54, 4.69)
        settle = gate(1.21, 1.93, 3.01, 3.92)
        arm(
            side,
            up,
            (
                29,
                72,
                -7 + 49 * narrow + 8 * short,
                135 + 24 * short + 1.5 * settle,
                -19,
                14,
                -4,
            ),
        )
        head(2 * up, -4 * up, -7 * settle)
        body(3 * up, 2 * up, -3 * settle)
    elif name == "cover_yawn":
        up = gate(0.48, 1.52, 3.56, 4.6)
        breathe_in = gate(0.86, 2.18, 2.57, 3.94)
        arm(side, up, (17, 72, 20, 126 + 4 * breathe_in, -46, 14, -4))
        head(-12 * gain * breathe_in + 5 * gate(3.22, 3.69, 3.84, 4.5), 3 * up, 3 * up)
        body(-5 * breathe_in + 4 * gate(3.28, 3.81, 3.97, 4.7))
    elif name == "wipe_brow":
        up = gate(0.25, 1.55, 3.43, 4.75)
        wipe = gate(1.46, 2.35, 2.49, 3.42)
        arm(
            side,
            up,
            (
                9 + 12 * wipe,
                93 + 14 * wipe,
                -7 + 30 * wipe,
                117 - 16 * wipe + 45 * short,
                -70 + 16 * wipe,
                17,
                -48 + 26 * wipe,
            ),
        )
        head(2 * up, -5 * wipe, 2 * up)
        body(3 * up, -4 * wipe)
    elif name in ("overhead_stretch", "side_stretch"):
        single = name == "side_stretch"
        lengthen = gate(1.25, 2.08, 2.92, 3.67)
        for j, s in enumerate((side,) if single else (side, other)):
            up = gate(0.27, 1.79, 3.14, 4.75, j * lag)
            arm(
                s,
                up,
                (
                    -5 + 4 * lengthen,
                    144 + 8 * lengthen,
                    -5 + 4 * lengthen,
                    23 - 11 * lengthen,
                    6,
                    3,
                    4 - 9 * lengthen,
                ),
            )
        head(-9 * lengthen, 2 * lengthen, -3 * lengthen if single else 0.0)
        body(-4 * lengthen, 2 * lengthen, 11 * gain * lengthen if single else 0.0)
    elif name == "shoulder_circles":
        for j, s in enumerate((side, other)):
            up = gate(0.28, 1.39, 3.67, 4.68, lag * j)
            circle = gate(1.08, 1.62, 3.42, 3.91, lag * j)
            a = rhythm(0.94, 1.38, -0.14 * j)
            b = rhythm(0.94, 1.38, np.pi / 2 - 0.14 * j)
            arm(
                s,
                up,
                (
                    75 + 11 * gain * circle * a,
                    8 + 11 * circle * b,
                    -5,
                    16 + 3 * circle * b,
                    40,
                    0,
                    4 * circle * a,
                ),
            )
        head(-3 * active, 6 * gate(0.48, 1.29, 2.12, 3.1))
        body(-1.8 * active)
    elif name == "quiet_sit":
        for j, s in enumerate((side, other)):
            settle = gate(0.22, 1.29, 3.79, 4.78, j * lag)
            arm(s, settle, (10.3, 19.4, 20.8 - 3 * j, 62.8 - 2 * j, 59, -1, -14))
        glance = gate(1.15, 1.94, 2.54, 3.49)
        head(8 * gain * glance, 5 * active, -2 * glance)
        body(2.5 * active, 1.6 * glance, 1.2 * active)
    elif name == "quiet_stand":
        shift = gate(0.63, 1.92, 2.97, 4.55)
        glance = gate(1.28, 1.99, 2.76, 3.76)
        arm(side, shift, (13.5, 5, 2, 20, 5, 1, -2))
        head(2.1 * glance, 9 * gain * glance, -1.7 * shift)
        body(0.8 * glance, 2.1 * shift, 1.4 * gain * shift)
    return out
