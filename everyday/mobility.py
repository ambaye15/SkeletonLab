"""Standing, bending and foot placement tasks for the free-base Skeleton Lab robot.

Only targets change. The controller still has to generate the motion using ground
reaction forces and bounded antagonistic actuators. Coordinates are metres, seconds
and radians. Positive x points to the subject's left and y points up.
"""

import numpy as np
from scipy.linalg import solve_banded

from skeleton.dynamics import smooth

TASKS = {
    "walk": (
        "Walk forward",
        "walking",
        "stand",
        "Take six alternating steps and bring the feet level.",
    ),
    "walk_slow": (
        "Walk slowly",
        "walking",
        "stand",
        "Take four short steps with a longer transfer of weight.",
    ),
    "walk_brisk": (
        "Walk briskly",
        "walking",
        "stand",
        "Take eight quick steps with a stronger arm swing.",
    ),
    "walk_stop": (
        "Walk, pause and resume",
        "walking",
        "stand",
        "Settle onto both feet midway, then take another pair of steps.",
    ),
    "walk_back": (
        "Walk backward",
        "walking",
        "stand",
        "Step backward cautiously with a short stride.",
    ),
    "march": (
        "March in place",
        "walking",
        "stand",
        "Lift alternate knees with a reciprocal arm swing.",
    ),
    "sidestep": (
        "Step sideways and return",
        "walking",
        "stand",
        "Lead with one foot and draw the other alongside, then reverse.",
    ),
    "knee_lift": (
        "Lift one knee",
        "balance",
        "stand",
        "Transfer weight, raise one knee, hold briefly and lower the foot.",
    ),
    "foot_tap": (
        "Tap a foot forward",
        "balance",
        "stand",
        "Place one foot forward and bring it back twice.",
    ),
    "weight_shift": (
        "Shift weight sideways",
        "balance",
        "stand",
        "Transfer weight from foot to foot while both soles stay planted.",
    ),
    "squat": (
        "Squat and rise",
        "bending",
        "stand",
        "Bend both knees and extend the arms forward for balance.",
    ),
    "bob": (
        "Shallow knee bends",
        "bending",
        "stand",
        "Make three shallow dips of varying depth.",
    ),
    "pickup": (
        "Reach down and lift",
        "bending",
        "stand",
        "Mime picking up a light item at shin height and lifting it toward the torso.",
    ),
    "hip_hinge": (
        "Bend forward",
        "bending",
        "stand",
        "Lean the trunk forward over softened knees and straighten again.",
    ),
}

# Foot placements, nominal horizontal travel per placement, and step time.
_WALK = {
    "walk": (6, 0.196, 0.655),
    "walk_slow": (4, 0.164, 0.84),
    "walk_brisk": (8, 0.182, 0.566),
    "walk_stop": (4, 0.202, 0.69),
    "walk_back": (6, 0.147, 0.68),
    "march": (6, 0.0, 0.674),
    "sidestep": (4, 0.0, 0.82),
}


def _rng(name, seed):
    # Independent, repeatable variation for each task, independent of dict order.
    return np.random.default_rng([int(seed), *name.encode("ascii")])


def gait(name, seed, side):
    """Return constructor arguments. The presence of steps selects a gait rig."""
    if name not in TASKS:
        raise KeyError(name)
    if side not in ("l", "r"):
        raise ValueError("Expected leading side l or r")
    if name not in _WALK:
        return {}
    rng = _rng(name, seed)
    n, d, p = _WALK[name]
    return {
        "steps": n,
        "stride": d * rng.uniform(0.965, 1.035),
        "period": p * rng.uniform(0.969, 1.031),
    }


def _preview(t, pack, forward):
    """Solve x - h/g d²x/dt² = pressure center in each horizontal axis."""
    dt = t[1] - t[0]
    share = pack[:, 9, None]
    cop = share * pack[:, [3, 5]] + (1 - share) * pack[:, [6, 8]]
    cop[:, 1] += forward
    # Extend the end conditions at rest so the last swing can decelerate.
    pad = round(0.8 / dt)
    cop = np.pad(cop, ((pad, pad), (0, 0)), mode="edge")
    r = 0.77 / (9.81 * dt**2)
    a = np.full((3, len(cop)), -r)
    a[1] = 1 + 2 * r
    a[1, [0, -1]] = 1 + r
    pack[:, [0, 2]] = solve_banded((1, 1), a, cop)[pad:-pad]


def _pulse(t, start, rise, hold, fall):
    return smooth((t - start) / rise) * smooth((start + rise + hold + fall - t) / fall)


def _steps(name, t, pack, side, rng, params, add):
    n = params["steps"]
    stride = params["stride"]
    period = params["period"]
    lead = int(side == "r")
    lateral = name == "sidestep"
    marching = name == "march"
    backward = name == "walk_back"
    gap = {"walk_stop": 0.98, "sidestep": 0.44}.get(name, 0.0)
    durations = period * rng.uniform(0.965, 1.035, n)
    durations *= n * period / durations.sum()
    start = (5 - gap - n * period) / 2
    feet = pack[:, 3:9].reshape(len(t), 2, 3)
    lateral_step = rng.uniform(0.112, 0.140)
    swing = np.zeros(len(t))
    active = np.zeros(len(t))
    # Each block starts and finishes in double support. Restarts begin with a
    # fresh half-stride so the second foot can draw level at the pause.
    count = n // 2 if gap else n
    # Lateral travel needs a longer transfer onto the supporting shoe.
    shift, swing_start, swing_duration = (
        (0.24, 0.20, 0.60) if lateral else (0.12, 0.075, 0.85)
    )
    for i, duration in enumerate(durations):
        if gap and i == count:
            start += gap
        k = (i + lead) % 2
        unit = i % count
        if lateral and i >= count:
            k = 1 - k
        u = (t - start) / duration
        z = np.clip((u - swing_start) / swing_duration, 0, 1)
        # Zero velocity and acceleration at toe-off and touch-down.
        lift = (4 * z * (1 - z)) ** 3
        transfer = smooth(u / shift) - smooth((u - (1 - shift)) / shift)
        pack[:, 9] += (k - 0.5) * transfer
        feet[:, k, 1] += rng.uniform(0.95, 1.05) * (0.092 if marching else 0.040) * lift
        if lateral:
            sign = (1 - 2 * lead) * (1 if i < count else -1)
            feet[:, k, 0] += sign * lateral_step * smooth(z)
        elif marching:
            feet[:, k, 2] += 0.05 * lift
        else:
            distance = stride * (1 if unit in (0, count - 1) else 2)
            feet[:, k, 2] += (-1 if backward else 1) * distance * smooth(z)
        pack[:, 1] += (0.006 if lateral else 0.009) * np.sin(
            np.pi * np.clip(u, 0, 1)
        ) ** 2
        # Smoothly couple arm swing to the phase of the opposite leg.
        if unit == 0:
            phase = np.clip((t - start) / period, 0, count)
            envelope = smooth(phase) * smooth(count - phase)
            swing += (1 - 2 * k) * np.cos(np.pi * phase) * envelope
            active += _pulse(t, start - 0.34, 0.34, period * count, 0.34)
        start += duration
    drop = max(0, 0.45 * (stride - 0.205)) + 0.21 * max(0.62 - period, 0)
    pack[:, 1] -= (drop + (0.009 if lateral else 0)) * active
    if lateral:
        add("spine.roll", 0.038 * (pack[:, 9] - 0.5))
        add(
            "neck.yaw",
            0.15 * (1 - 2 * lead) * (2 * smooth((2.65 - t) / 0.3) - 1) * active,
        )
        swing *= 0.33
    if backward:
        swing *= -0.7
    gain = {"walk_slow": 0.17, "walk_brisk": 0.34, "march": 0.35}.get(name, 0.255)
    add("spine.yaw", 0.087 * swing)
    add("spine.pitch", (0.055 if not backward else -0.025) * active)
    for s, k in [("l", 1), ("r", -1)]:
        add(f"shoulder_{s}.flexion", gain * k * swing)
        add(f"shoulder_{s}.abduction", (0.23 if lateral else 0.025) * active)
        add(
            f"elbow_{s}.flexion",
            (0.41 if marching else 0.14) * active + 0.10 * k * swing,
        )


def modify(name, t, pack, robot, seed, side):
    """Write a five-second task into the robot controller's plan in place."""
    params = gait(name, seed, side)
    rng = _rng(name, seed)
    rng.random(2)
    sign = 1 if side == "l" else -1
    # Remove every latent flap and extra twist, including any start-up variation.
    pack[:, 10 + robot.upper] = 0.0
    pack[:, 1] = 0.72
    pack[:, 3:10] = [0.09, 0.05385, 0.0, -0.09, 0.05385, 0.0, 0.5]

    def add(joint, values):
        pack[:, 10 + robot.m.joint(joint).id] += values

    # Seeded relaxed posture and coherent low-amplitude respiratory movement.
    phase = rng.uniform(-np.pi, np.pi)
    breathing = np.sin(2 * np.pi * t * rng.uniform(0.21, 0.31) + phase)
    gate = _pulse(t, 0.12, 0.47, 3.82, 0.47)
    add("spine.pitch", 0.012 + 0.009 * breathing)
    add("neck.pitch", -0.006 * breathing)
    for s, k in [("l", 1), ("r", -1)]:
        add(f"shoulder_{s}.abduction", rng.uniform(0.132, 0.161))
        add(f"shoulder_{s}.flexion", rng.uniform(0.032, 0.065) + 0.008 * k * breathing)
        add(f"elbow_{s}.flexion", rng.uniform(0.21, 0.26))
        add(f"wrist_{s}.flexion", rng.uniform(-0.05, 0.01))
    forward = 0.025
    if params:
        _steps(name, t, pack, side, rng, params, add)
    elif name == "weight_shift":
        phase = 2 * np.pi * rng.uniform(0.41, 0.49) * (t - 0.35)
        sway = sign * gate * np.sin(phase)
        pack[:, 9] += rng.uniform(0.385, 0.447) * sway
        pack[:, 1] -= 0.009 * sway**2
        add("spine.roll", -0.095 * sway)
        add("neck.roll", 0.062 * sway)
        for s, k in [("l", 1), ("r", -1)]:
            add(f"shoulder_{s}.abduction", 0.069 * (gate - k * sway))
    elif name in ("foot_tap", "knee_lift"):
        k = int(side == "r")
        h = 4 + 3 * k
        high = name == "knee_lift"
        for start in [0.48] if high else [0.34, 2.51]:
            stance = _pulse(t, start, 0.50, 2.85 if high else 0.95, 0.50)
            pack[:, 9] += (k - 0.5) * stance
            if high:
                up = _pulse(t, start + 0.62, 0.67, 1.21, 0.67)
                reach = up
            else:
                up = _pulse(t, start + 0.51, 0.16, 0.07, 0.16) + _pulse(
                    t, start + 1.02, 0.16, 0.07, 0.16
                )
                reach = _pulse(t, start + 0.51, 0.39, 0.12, 0.39)
            pack[:, h] += rng.uniform(0.133, 0.156) * up if high else 0.044 * up
            pack[:, h + 1] += (
                rng.uniform(0.100, 0.132) * reach if high else 0.165 * reach
            )
            add("spine.roll", 0.038 * sign * stance)
            add("spine.yaw", -0.076 * sign * reach)
            for s in ("l", "r"):
                add(f"shoulder_{s}.flexion", (-0.16 if s == side else 0.25) * reach)
                add(f"shoulder_{s}.abduction", 0.25 * stance)
                add(f"elbow_{s}.flexion", 0.17 * reach)
    else:
        delay = rng.uniform(-0.10, 0.10)
        if name == "bob":
            dip = sum(
                _pulse(t, start + delay, 0.57, 0.10, 0.56) * rng.uniform(0.84, 1.05)
                for start in [0.40, 1.86, 3.33]
            )
        else:
            dip = _pulse(t, 0.53 + delay, 1.38, 0.78, 1.53)
        amplitude = rng.uniform(0.93, 1.03)
        depth, pitch = {
            "squat": (0.163, 0.30),
            "bob": (0.071, 0.145),
            "pickup": (0.149, 0.91),
            "hip_hinge": (0.035, 0.65),
        }[name]
        pack[:, 1] -= amplitude * depth * dip
        tilt = amplitude * pitch * dip
        add("spine.pitch", tilt)
        add("neck.pitch", -0.42 * tilt)
        if name == "pickup":
            carry = _pulse(t, 2.36 + delay, 1.33, 0.48, 0.65)
            add("spine.yaw", 0.11 * sign * dip)
            add("spine.roll", -0.075 * sign * dip)
            add("neck.yaw", 0.08 * sign * dip)
            add("neck.pitch", 0.21 * dip)
        for s in ("l", "r"):
            if name in ("squat", "bob"):
                add(f"shoulder_{s}.flexion", (1.26 if name == "squat" else 0.43) * dip)
                add(f"elbow_{s}.flexion", 0.11 * dip)
            elif name == "pickup" and s == side:
                add(f"shoulder_{s}.flexion", 1.04 * tilt + 0.27 * carry)
                add(f"elbow_{s}.flexion", -0.17 * dip + 0.98 * carry)
                add(f"wrist_{s}.flexion", 0.18 * carry)
            elif name == "pickup":
                add(f"shoulder_{s}.abduction", 0.28 * dip)
                add(f"elbow_{s}.flexion", 0.36 * dip)
            else:
                add(f"shoulder_{s}.flexion", 0.87 * tilt)
                add(f"elbow_{s}.flexion", -0.09 * dip)
    _preview(t, pack, forward)
