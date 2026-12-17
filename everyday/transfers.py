"""Chair transfers using the existing unactuated-base muscle controller.

A sagittal two-link construction with fixed shoe targets supplies a feasible
initial configuration and a center-of-mass reference. Only the initial state
is assigned to the live robot. The subsequent motion and all support forces
come from MuJoCo integration.
"""

from dataclasses import replace

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

from skeleton.dynamics import Robot, preset, smooth

TASKS = {
    "stand_up": (
        "Stand up from a chair",
        "Chair transfers",
        "transfer",
        "Lean forward, transfer weight onto both feet and rise.",
    ),
    "sit_down": (
        "Sit down on a chair",
        "Chair transfers",
        "transfer",
        "Bend both knees, move the hips back and settle on the seat.",
    ),
    "rise_sit": (
        "Stand and sit again",
        "Chair transfers",
        "transfer",
        "Stand up, pause briefly and return to the chair.",
    ),
    "sit_rise": (
        "Sit and stand again",
        "Chair transfers",
        "transfer",
        "Lower onto the chair, pause briefly and stand up.",
    ),
}
# Required contact states at the beginning, optionally the middle, and the end.
CONTACT = {
    "stand_up": (True, False),
    "sit_down": (False, True),
    "rise_sit": (True, False, True),
    "sit_rise": (False, True, False),
}


class Transfer(Robot):
    """Change the planned load distribution during the forward lean."""

    def control(self, ref, vel, acc):
        # The last spline component is the planned transfer phase. The base
        # controller expects root position in seated mode, COM in standing mode.
        self.seat = bool(ref[-1] < 0.165)
        if self.seat:
            ref = ref.copy()
            vel = vel.copy()
            acc = acc.copy()
            ref[2] = self.origin
            vel[2] = 0
            acc[2] = 0
        try:
            super().control(ref[:-1], vel[:-1], acc[:-1])
        finally:
            # Always retain the stricter standing fall check in Robot.run().
            self.seat = False


def configure(name, seed, side, arms, breadth):
    """Create one five-second trial. Transfers are symmetric in the two legs."""
    if name not in TASKS:
        raise KeyError(name)
    rng = np.random.default_rng([seed, 17319])
    foot = rng.uniform(0.161, 0.181)
    lean = rng.uniform(0.495, 0.57)
    c = replace(
        preset("rock"), seconds=5, fps=60, arms=arms, breadth=breadth, seed=seed
    )
    r = Transfer(c, "muscle", adaptive=True, style="bio_guarded")
    m, d = r.m, r.d
    t = r.f.x
    if len(CONTACT[name]) == 2:
        duration = rng.uniform(2.62, 2.96)
        phase = (t - (5 - duration) / 2) / duration
    else:
        phase = np.minimum(t - 0.28, 4.72 - t) / rng.uniform(1.93, 2.04)
    u = np.clip(phase, 0, 1)
    if not CONTACT[name][0]:
        u = 1 - u
    r.transfer = name
    r.origin = 0.040
    r.seat = False
    # Undo the seated-only 0.67 scaling to use the standard standing gains.
    r.speed /= 0.67
    ankle_z = r.origin + foot
    rise = smooth((u - 0.33) / 0.58)
    advance = smooth((u - 0.36) / 0.56)
    bend = smooth(u / 0.33) * (1 - smooth((u - 0.41) / 0.56))
    z = r.origin + foot * advance
    height = 0.48455 + (0.72 - 0.48455) * rise
    q = np.zeros((len(t), m.nv))
    q[:, 1] = height
    q[:, 2] = z

    def put(j, v):
        q[:, m.joint(j).id] = v

    put("spine.pitch", 0.078 * (1 - rise) + lean * bend)
    put("neck.pitch", -0.42 * lean * bend)
    # Thigh and shank lengths follow the model, with both soles level.
    thigh, shin = 0.36, 0.34
    y = height - 0.05385
    reach = ankle_z - z
    knee = np.arccos((y**2 + reach**2 - thigh**2 - shin**2) / (2 * thigh * shin))
    hip = np.arctan2(shin * np.sin(knee), thigh + shin * np.cos(knee)) + np.arctan2(
        reach, y
    )
    for s in ("l", "r"):
        put("hip_" + s + ".flexion", hip)
        put("knee_" + s + ".flexion", knee)
        put("ankle_" + s + ".pitch", hip - knee)
        put("shoulder_" + s + ".abduction", 0.18)
        put("shoulder_" + s + ".flexion", 0.07 + 0.57 * (1 - rise) + 0.77 * bend)
        put("elbow_" + s + ".flexion", 0.25 + 0.42 * (1 - rise) - 0.18 * bend)
    pack = np.zeros((len(t), 10 + m.nv + 1))
    pack[:, 3:10] = [0.09, 0.05385, ankle_z, -0.09, 0.05385, ankle_z, 0.5]
    pack[:, 1] = height
    pack[:, -1] = u
    pack[:, 10 + r.upper] = q[:, r.upper]
    # Compute the mass-weighted COM on a separate kinematics workspace.
    preview = mj.MjData(m)
    for i, row in enumerate(q):
        preview.qpos[:] = row
        mj.mj_kinematics(m, preview)
        mj.mj_comPos(m, preview)
        pack[i, 2] = preview.subtree_com[1, 2]
    r.f = CubicSpline(t, pack)
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    r.rest = d.qpos.copy()
    return r


def verify(r, x, checks):
    """Require sustained seat loading or unloading and the expected height in each hold."""
    if not checks["completed"]:
        checks["passed"] = False
        return
    load = x["support"]
    h = x["q"][:, 1]
    checks["support"] = float((load.sum(axis=1) > 5).mean())
    expected = CONTACT[r.transfer]
    windows = [slice(0, 100), slice(-100, None)]
    if len(expected) == 3:
        mid = len(h) // 2
        windows.insert(1, slice(mid - 50, mid + 50))
    ok = True
    for w, sitting in zip(windows, expected, strict=True):
        on_seat = (load[w, 2] > 40) & (h[w] < 0.51)
        standing = (load[w, 2] < 5) & (h[w] > 0.69)
        ok &= bool((on_seat if sitting else standing).mean() >= 0.95)
    checks["seat_load_median_n"] = [float(np.median(load[w, 2])) for w in windows]
    checks["pelvis_height_m"] = [float(np.median(h[w])) for w in windows]
    checks["transfer_verified"] = ok
    # Same thresholds as robust.bank.audit, using combined ground and seat support.
    checks["passed"] = bool(
        ok
        and checks["support"] >= 0.99
        and checks["max_rms"] < 5
        and checks["limit_excess"] < 2
        and checks["slip_p95_cm_s"] is not None
        and checks["slip_p95_cm_s"] < 2
        and checks["sampled_self_mm"] < 10
    )
