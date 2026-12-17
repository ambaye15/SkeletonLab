"""Everyday activities use the free-base controller of the original motion study.

Programs supply references only. The controller settles for 0.8 s and then
integrates every trial, including any transitions, at 500 Hz.
"""

from dataclasses import replace
from importlib import import_module

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

from robust.bank import audit
from robust.control import EXTRA, drive
from skeleton.dynamics import Robot, preset, smooth
from skeleton.simulate import sample
from slr.motion import DOF_IDS

BASE = {
    "flap": (
        "Hand flapping",
        "Reference patterns",
        "stand",
        "Alternating components of repeated arm and wrist motion.",
    ),
    "rock": (
        "Seated rocking",
        "Reference patterns",
        "sit",
        "Recurrent trunk flexion and extension while seated.",
    ),
    "both": (
        "Flapping and rocking",
        "Reference patterns",
        "sit",
        "Hand movements over a slower trunk rhythm.",
    ),
    "seated_flap": (
        "Seated flapping",
        "Reference patterns",
        "sit",
        "The standing arm program with seated support.",
    ),
}
MODULES = ("gestures", "objects", "play", "mobility", "transfers")


def registry():
    table = {k: (None, v) for k, v in BASE.items()}
    for group in MODULES:
        path = f"everyday.{group}"
        module = import_module(path)
        for slug, (title, family, posture, detail) in module.TASKS.items():
            if slug in table:
                raise ValueError(f"Duplicate activity {slug}")
            table[slug] = (
                group,
                (title, family[0].upper() + family[1:], posture, detail),
            )
    return table


def catalog():
    return [
        {
            "task": k,
            "title": title,
            "family": family,
            "posture": posture,
            "description": desc,
            "props": group in ("objects", "play"),
            "mixable": group in (None, "gestures"),
        }
        for k, (group, (title, family, posture, desc)) in registry().items()
    ]


def neutral(seated):
    p = {}
    for hand in "lr":
        p[f"shoulder_{hand}.abduction"] = 14.0 if seated else 12.0
        p[f"shoulder_{hand}.flexion"] = 18.0 if seated else 6.0
        p[f"elbow_{hand}.flexion"] = 44.0 if seated else 18.0
    return p


def pattern(name, t, seed):
    base = "flap" if name == "seated_flap" else name
    style = {"flap": "bio_folded", "rock": "bio_guarded", "both": "bio_separate"}[base]
    c = replace(preset(base), seed=seed, seconds=5, fps=60)
    if base == "both":
        c = replace(c, amplitude=10.0, rate=0.82)
    times, values = drive(c, DOF_IDS, 0.72, style, seed)
    angles = np.rad2deg(
        CubicSpline(times, values, bc_type="clamped")(np.clip(t, times[0], times[-1]))
    )
    return {
        k: angles[:, j]
        for j, k in enumerate([*DOF_IDS, *EXTRA])
        if k.startswith(("neck", "spine", "shoulder", "elbow", "wrist"))
    }


def upper(name, group, t, seed, side, r):
    out = np.zeros((len(t), r.m.nv))
    q = neutral(r.seat)
    if group is None:
        q.update(pattern(name, t, seed))
    else:
        params = (
            {"arms": r.c.arms, "breadth": r.c.breadth}
            if group in ("objects", "gestures", "play")
            else {}
        )
        q.update(
            import_module("everyday." + group).targets(name, t, seed, side, **params)
        )
    for joint, a in q.items():
        idx = r.names.index(joint)
        if idx not in r.upper:
            raise ValueError(joint)
        out[:, idx] = np.deg2rad(a)
    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite reference for {name}")
    return out[:, r.upper]


def setup(names, seed, side, arms, breadth):
    table = registry()
    if not names or not all(k in table for k in names):
        raise ValueError(
            "Unknown task. Run python -m everyday list to see available activities."
        )
    if (
        not 0 <= seed <= 10000000
        or side not in ("r", "l")
        or not (0.9 <= arms <= 1.1 and 0.9 <= breadth <= 1.1)
    ):
        raise ValueError(
            "Use seed 0..10000000, side l or r, and proportional scales 0.90..1.10"
        )
    group, (title, family, posture, desc) = table[names[0]]
    if len(names) > 1:
        if len(names) > 20 or any(
            table[n][0] not in (None, "gestures") or table[n][1][2] != posture
            for n in names
        ):
            raise ValueError(
                "Use up to 20 mixable tasks sharing a seated or standing posture. Run everyday list for choices."
            )
        family = "Sequence"
        title = " → ".join(table[n][1][0] for n in names)
        desc = "Five seconds per action with one second for each transition."
    n = names[0]
    duration = 6 * len(names) - 1
    segments = []
    for i, task in enumerate(names):
        if i:
            segments.append(
                {
                    "start": 6 * i - 1,
                    "stop": 6 * i,
                    "task": "transition",
                    "kind": "transition",
                    "source": names[i - 1],
                    "destination": task,
                }
            )
        segments.append(
            {
                "start": 6 * i,
                "stop": 6 * i + 5,
                "task": task,
                "kind": "reference" if task in BASE else "everyday",
            }
        )
    meta = {
        "task": n if len(names) == 1 else "sequence",
        "title": title,
        "family": family,
        "posture": posture,
        "description": desc,
        "side": side,
        "seed": seed,
        "arms": arms,
        "breadth": breadth,
        "duration_s": duration,
        "segments": segments,
        "sampling_hz": 500,
        "rig_hz": 24,
        "measurement_hz": 12,
        "program": group or "reference",
    }
    if group == "transfers":
        from .transfers import configure

        return configure(n, seed, side, arms, breadth), meta
    opts = {}
    if group == "mobility":
        from .mobility import gait

        opts = gait(n, seed, side)
    base = "walk" if "steps" in opts else ("rock" if posture == "sit" else "flap")
    c = replace(
        preset(base), seed=seed, seconds=duration, fps=60, arms=arms, breadth=breadth
    )
    r = Robot(
        c,
        "muscle",
        adaptive=True,
        style=None if base == "walk" else "bio_folded",
        **opts,
    )
    t = r.f.x.copy()
    pack = r.f(t)
    if group == "mobility":
        from .mobility import modify

        modify(n, t, pack, r, seed, side)
    else:
        u = np.zeros((len(t), len(r.upper)))
        for i, task in enumerate(names):
            local = t - 6 * i
            # Hold each end in the gaps. Blend command angles before physical simulation.
            use = (local >= -1.00001) & (local <= 6.00001)
            rampin = smooth(local[use] + 1) if i else 1.0
            rampout = smooth(6 - local[use]) if i < len(names) - 1 else 1.0
            phase = np.clip(local[use], 0, 5)
            q = upper(task, table[task][0], phase, seed + i * 919, side, r)
            u[use] += q * (np.broadcast_to(rampin * rampout, phase.shape)[:, None])
        pack[:, 10 + r.upper] = u
        phi = np.random.default_rng(seed + 502).uniform(0, 2 * np.pi)
        pack[:, 10 + r.names.index("spine.pitch")] += np.deg2rad(0.31) * np.sin(
            t * 1.62 + phi
        )
        pack[:, 10 + r.names.index("neck.pitch")] -= np.deg2rad(0.16) * np.sin(
            t * 1.62 + phi + 0.27
        )
    r.f = CubicSpline(t, pack)
    r.d.qpos[r.upper] = r.f(0)[10 + r.upper]
    mj.mj_forward(r.m, r.d)
    r.rest = r.d.qpos.copy()
    return r, meta


def attach(rig, meta):
    n = len(rig["times"])
    props = []
    if meta["program"] in ("objects", "play"):
        objects = import_module("everyday." + meta["program"])
        props = objects.props(meta["task"], rig, meta["side"])
        if hasattr(objects, "curl"):
            curls = objects.curl(meta["task"], rig["times"], meta["side"])
            if curls is not None:
                rig["curl"] = np.asarray(curls, float)
    if len(props) > 215 or len({p[0] for p in props}) != len(props):
        raise ValueError("Invalid or duplicate prop labels")
    rig.update(
        daily_task=np.array(meta["task"]),
        prop_label=np.array([p[0] for p in props], dtype=str),
        prop_kind=np.array([p[1] for p in props], dtype=str),
        prop_size=np.array([p[2] for p in props], float).reshape(-1, 3),
        prop_rgb=np.array([p[3] for p in props], float).reshape(-1, 3),
        prop_pose=np.array([p[4] for p in props], float).reshape(-1, n, 4, 4),
    )
    if np.shape(rig["curl"]) != (n, 2) or not np.isfinite(rig["curl"]).all():
        raise ValueError("Invalid hand targets")
    for k in ("prop_pose", "prop_size", "prop_rgb"):
        if not np.isfinite(rig[k]).all():
            raise ValueError(k)
    if len(props):
        a = rig["prop_pose"]
        if (
            (rig["prop_size"] <= 0).any()
            or not np.allclose(a[..., 3, :], [0, 0, 0, 1])
            or not np.allclose(np.linalg.det(a[..., :3, :3]), 1, atol=1.0e-4)
        ):
            raise ValueError("Invalid rigid prop placement")
    meta.update(
        props=list(map(str, rig["prop_label"])),
        prop_physics="kinematic visual props, excluded from body target"
        if props
        else "none",
    )
    return rig


def simulate(name, seed=42, side="r", arms=1.0, breadth=1.0, *, dynamics=False):
    names = [name] if isinstance(name, str) else list(name)
    r, meta = setup(names, seed, side, arms, breadth)
    x = r.run()
    checks = audit(r, x)
    if not checks["completed"]:
        raise RuntimeError(
            f"Simulation interrupted for {name} at {len(x.get('time', ()))} samples"
        )
    checks.pop("task", None)
    checks.pop("primary", None)
    checks.pop("rms_deg", None)
    if meta["program"] == "transfers":
        from .transfers import verify

        verify(r, x, checks)
    meta.update(mechanics=checks, passed=bool(checks["passed"]))
    rig = sample(r, x, 24)
    flex = np.stack(
        [x["q"][:, r.names.index("wrist_" + a + ".flexion")] for a in "lr"], axis=1
    )
    lag = np.maximum(0, np.rint(500 * rig["times"]).astype(int) - 25)
    rig.update(
        curl=0.24
        + 0.22 * np.tanh(flex[lag] * 1.7)
        + 0.05 * np.cos(3 * rig["times"][:, None]),
        detail=True,
    )
    attach(rig, meta)
    if dynamics:
        return rig, meta, dict(**x, joint_names=np.array(r.names))
    return rig, meta
