"""Articulated Skeleton Lab body and bounded MuJoCo tracking controller."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

import numpy as np
from .targets import TASKS, SEATED, target

FACE_OFFSETS: dict = {
    "nose": (0.0, -0.01, 0.09),
    "eye_l": (0.03, 0.02, 0.08),
    "eye_r": (-0.03, 0.02, 0.08),
    "ear_l": (0.08, 0.0, 0.0),
    "ear_r": (-0.08, 0.0, 0.0),
}

TRANSLATION_DOFS: tuple[str, ...] = ("root.x", "root.y", "root.z")

#: Rotation DOFs, in degrees.
ROTATION_DOFS: tuple[str, ...] = (
    "root.yaw",
    "root.pitch",
    "root.roll",
    "spine.pitch",
    "spine.yaw",
    "spine.roll",
    "neck.pitch",
    "neck.yaw",
    "neck.roll",
    "shoulder_l.abduction",
    "shoulder_l.flexion",
    "shoulder_r.abduction",
    "shoulder_r.flexion",
    "elbow_l.flexion",
    "elbow_r.flexion",
    "wrist_l.flexion",
    "wrist_l.deviation",
    "wrist_r.flexion",
    "wrist_r.deviation",
    "hip_l.flexion",
    "hip_l.abduction",
    "hip_r.flexion",
    "hip_r.abduction",
    "knee_l.flexion",
    "knee_r.flexion",
)

DOF_IDS: tuple[str, ...] = TRANSLATION_DOFS + ROTATION_DOFS


@dataclass(frozen=True)
class Case:
    version: int = 2
    movement: str = "rock"
    backend: str = "mujoco"
    room: str = "living_room"
    seed: int = 13
    seconds: float = 6.0
    fps: int = 20
    scale: float = 1.0
    rate: float = 1.0
    amplitude: float = 12.0
    view: float = 30.0
    lighting: str = "steady"
    camera_sway_px: float = 0.0
    occluder: bool = False
    other_person: bool = False
    width: int = 160
    height: int = 128
    stiffness: float = 1.0
    freeze_subject: bool = False
    variation: float = 0.65
    arms: float = 1.0
    breadth: float = 1.0
    passer: bool = False
    phase_lead: float = 0.0

    def __post_init__(self):
        if not (
            0 <= self.variation <= 2
            and 0.8 <= self.arms <= 1.2
            and 0.8 <= self.breadth <= 1.2
            and 0 <= self.phase_lead <= 0.15
        ):
            raise ValueError("Invalid proportions, variability or lead")
        if (
            any(
                type(x) is not int
                for x in (self.fps, self.width, self.height, self.seed)
            )
            or self.width % 2
            or self.height % 2
        ):
            raise ValueError("Use integer fps and even image dimensions for MP4.")
        if self.freeze_subject and self.backend != "kinematic":
            raise ValueError("Use the kinematic backend to freeze the subject exactly.")
        if not 0 <= self.camera_sway_px <= 30:
            raise ValueError("Camera sway must be 0 to 30 pixels")
        if not np.isfinite(self.view):
            raise ValueError("Camera angle must be finite")
        if (
            self.version != 2
            or self.movement not in TASKS
            or self.backend not in ("kinematic", "mujoco")
        ):
            raise ValueError("Unsupported version, movement or backend")
        if self.room not in (
            "classroom",
            "living_room",
            "studio",
        ) or self.lighting not in (
            "steady",
            "flicker",
            "moving_shadow",
        ):
            raise ValueError("Unknown room or lighting")
        if not (
            4 <= self.fps <= 120
            and 0.5 <= self.seconds <= 120
            and 48 <= self.width <= 1920
            and 48 <= self.height <= 1080
            and 0.65 <= self.scale <= 1.4
            and 0 < self.rate < self.fps / 2
            and 0 < self.amplitude <= 45
            and 0.1 <= self.stiffness <= 5
        ):
            raise ValueError("Unsupported sampling, size, scale or control settings")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def make_model(c, sitting, xml_only=False):
    import mujoco as mj

    s = c.scale
    xml = Element("mujoco", model="segmented_human")
    SubElement(xml, "compiler", angle="degree", autolimits="true")
    SubElement(
        xml, "option", gravity="0 -9.81 0", integrator="implicitfast", timestep=".002"
    )
    w = SubElement(xml, "worldbody")

    def vec(x):
        return " ".join(str(v) for v in x)

    def pos(x):
        return vec(np.array(x) * s)

    def geom(body, name, p, size, mass, typ="ellipsoid", color=".13 .53 .63 1"):
        return SubElement(
            body,
            "geom",
            name=name,
            type=typ,
            pos=pos(p),
            size=pos(size),
            mass=str(mass * s**3),
            rgba=color,
            contype="1" if body is w else "2",
            conaffinity="2" if body is w else "1",
            friction="0.9 0.01 0.001",
        )

    geom(w, "floor", (0, -0.08, 0), (4, 0.08, 4), 1, "box", ".62 .67 .66 1")
    if sitting:
        geom(
            w,
            "seat",
            (0, 0.37, -0.062),
            (0.27, 0.035, 0.154),
            1,
            "box",
            ".47 .32 .23 1",
        )
        geom(
            w,
            "chair_back",
            (0, 0.61, -0.23),
            (0.27, 0.23, 0.025),
            1,
            "box",
            ".55 .36 .23 1",
        )
        for i, x in enumerate((-0.21, 0.21)):
            for j, z in enumerate((-0.172, 0.055)):
                geom(
                    w,
                    f"leg{i}{j}",
                    (x, 0.17, z),
                    (0.025, 0.17, 0.025),
                    1,
                    "box",
                    ".45 .33 .29 1",
                )

    def body(parent, name, p):
        return SubElement(parent, "body", name=name, pos=pos(p))

    def site(b, n, p=(0, 0, 0)):
        SubElement(b, "site", name=n, pos=pos(p), size=".002")

    def j(b, n, axis, limit=None, slide=False):
        a = dict(
            name=n,
            type="slide" if slide else "hinge",
            axis=vec(axis),
            damping="2" if slide else ".45",
            armature=".02",
        )
        if limit:
            a["range"] = vec(limit)
        SubElement(b, "joint", **a)

    height = (0.485 if sitting else 0.745) * s
    root = body(w, "base", (0, 0, 0))
    for i, axis in enumerate(np.eye(3)):
        j(root, "root." + "xyz"[i], axis, slide=True)

    def trunk(b, n):
        for dof, axis in [
            ("yaw", (0, 1, 0)),
            ("pitch", (1, 0, 0)),
            ("roll", (0, 0, 1)),
        ]:
            j(b, n + "." + dof, axis, (-65, 65))

    trunk(root, "root")
    geom(root, "pelvis", (0, 0, 0), (0.125, 0.08, 0.09), 7)
    site(root, "root")
    chest = body(root, "torso", (0, 0, 0))
    trunk(chest, "spine")
    geom(chest, "trunk", (0, 0.2, 0), (0.149 * c.breadth, 0.23, 0.09), 15)
    site(chest, "chest", (0, 0.4, 0))
    head = body(chest, "headbody", (0, 0.48, 0))
    trunk(head, "neck")
    skin = ".78 .53 .39 1"
    geom(head, "head", (0, 0.1, 0), (0.09, 0.108, 0.093), 3, color=skin)
    site(head, "head_center", (0, 0.1, 0))
    site(head, "neck_top")
    for n, offset in FACE_OFFSETS.items():
        site(head, n, np.array(offset) + [0, 0.1, 0])
    for side, k in [("l", 1), ("r", -1)]:
        sh = body(chest, "upperarm_" + side, (k * 0.15 * c.breadth, 0.4, 0))
        j(sh, "shoulder_" + side + ".abduction", (0, 0, k), (-60, 150))
        j(sh, "shoulder_" + side + ".flexion", (-1, 0, 0), (-85, 160))
        site(sh, "shoulder_" + side)
        geom(
            sh,
            "upperarm_" + side,
            (0, -0.12 * c.arms, 0),
            (0.044, 0.139 * c.arms, 0.046),
            1.4,
        )
        el = body(sh, "forearm_" + side, (0, -0.24 * c.arms, 0))
        j(el, "elbow_" + side + ".flexion", (-1, 0, 0), (-5, 155))
        site(el, "elbow_" + side)
        geom(
            el,
            "forearm_" + side,
            (0, -0.11 * c.arms, 0),
            (0.034, 0.124 * c.arms, 0.035),
            0.9,
            color=skin,
        )
        wr = body(el, "handbody_" + side, (0, -0.22 * c.arms, 0))
        j(wr, "wrist_" + side + ".deviation", (0, 0, k), (-50, 50))
        j(wr, "wrist_" + side + ".flexion", (-1, 0, 0), (-80, 80))
        site(wr, "wrist_" + side)
        site(wr, "hand_" + side, (0, -0.09, 0))
        geom(wr, "hand_" + side, (0, -0.045, 0), (0.037, 0.06, 0.025), 0.35, color=skin)
        hip = body(root, "thighbody_" + side, (k * 0.09, 0, 0))
        j(hip, "hip_" + side + ".abduction", (0, 0, k), (-40, 65))
        j(hip, "hip_" + side + ".flexion", (-1, 0, 0), (-65, 140))
        site(hip, "hip_" + side)
        geom(hip, "thigh_" + side, (0, -0.18, 0), (0.059, 0.19, 0.059), 4)
        knee = body(hip, "shinbody_" + side, (0, -0.36, 0))
        j(knee, "knee_" + side + ".flexion", (1, 0, 0), (-5, 155))
        site(knee, "knee_" + side)
        geom(knee, "shin_" + side, (0, -0.17, 0), (0.047, 0.18, 0.045), 2.3)
        site(knee, "ankle_" + side, (0, -0.34, 0))
        site(knee, "toe_" + side, (0, -0.34, 0.12))
        geom(
            knee,
            "shoe_" + side,
            (0, -0.34, 0.055),
            (0.05, 0.045, 0.105),
            0.7,
            color=".18 .26 .31 1",
        )
    if xml_only:
        return xml
    return mj.MjModel.from_xml_string(tostring(xml, encoding="unicode")), height


def run_motion(c, reference=None):
    import mujoco as mj

    sitting = c.movement in SEATED
    model, h = make_model(c, sitting)
    data = mj.MjData(model)
    ids = [model.joint(n).id for n in DOF_IDS]
    adr = model.jnt_qposadr[ids]
    va = model.jnt_dofadr[ids]
    t, cmd = target(c, DOF_IDS, h)
    if reference is not None:
        if reference.shape != cmd.shape or not np.isfinite(reference).all():
            raise ValueError("Invalid motion reference")
        cmd = reference.copy()
    lo, hi = model.jnt_range[ids[3:]].T
    cmd[:, 3:] = np.clip(cmd[:, 3:], lo + 0.01, hi - 0.01)
    if c.freeze_subject:
        cmd[:] = cmd[0].copy()
    dt = 1 / c.fps
    sub = int(np.ceil(dt / 0.002))
    model.opt.timestep = dt / sub
    # Independent effort and slew limits. Root translations use N, rotations use N m.
    table = {
        "root": (1300, 98, 135),
        "spine": (600, 55, 100),
        "neck": (65, 4.5, 12),
        "shoulder": (95, 7.0, 32),
        "elbow": (52, 3.6, 19),
        "wrist": (17, 1.2, 4),
        "hip": (510, 23, 85),
        "knee": (285, 12, 65),
    }
    kp, kd, limit = np.array(
        [table[n.split(".")[0].split("_")[0]] for n in DOF_IDS], float
    ).T
    kp[:3] = [2000, 0, 2000]
    kd[:3] = [210, 0, 210]
    limit[:3] = [160, 0, 160]
    kp *= c.stiffness
    kd *= np.sqrt(c.stiffness)
    last = np.zeros(len(kp))
    delta = limit * model.opt.timestep * 19
    # Feedforward approximately offsets inertia, capped before adding feedback.
    accel = np.gradient(np.gradient(cmd, dt, axis=0), dt, axis=0)
    accel = np.clip(accel, -100, 100)
    inertia = np.array(
        [0.0] * 6
        + [2.0, 0.24, 1.9, 0.05, 0.04, 0.05]
        + [0.18] * 4
        + [0.055] * 2
        + [0.019] * 4
        + [0.63] * 4
        + [0.13] * 2
    )

    def control(q, dq, dd=0):
        u = (
            kp * (q + c.phase_lead * dq - data.qpos[adr])
            + kd * (dq - data.qvel[va])
            + data.qfrc_bias[va]
            + inertia * dd
        )
        last[:] = np.clip(np.clip(u, -limit, limit), last - delta, last + delta)
        data.qfrc_applied[va] = last

    data.qpos[adr] = cmd[0]
    if sitting and c.backend == "mujoco":
        data.qpos[adr[[22, 24, 26, 27]]] = np.deg2rad(74)
    mj.mj_forward(model, data)
    if c.backend == "mujoco":
        for _ in range(round((2.2 if sitting else 0.75) / model.opt.timestep)):
            control(cmd[0], 0)
            mj.mj_step(model, data)
    log = {
        k: []
        for k in (
            "joint_positions",
            "q",
            "qd",
            "torque",
            "part_pos",
            "part_rot",
            "seat_force",
            "floor_force",
            "com",
        )
    }
    for i, q in enumerate(cmd):
        if c.backend == "kinematic":
            data.qpos[adr] = q
            data.qvel[va] = (cmd[min(i + 1, len(cmd) - 1)] - cmd[max(0, i - 1)]) / (
                (1 if i in (0, len(cmd) - 1) else 2) * dt
            )
        elif i:
            for k in range(sub):
                control(
                    cmd[i - 1] + (q - cmd[i - 1]) * k / sub,
                    (q - cmd[i - 1]) / dt,
                    accel[i - 1],
                )
                mj.mj_step(model, data)
        mj.mj_forward(model, data)
        loads = {"seat": 0.0, "floor": 0.0}
        if c.backend == "mujoco":
            for n in range(data.ncon):
                ct = data.contact[n]
                names = {model.geom(int(g)).name for g in ct.geom}
                for key in loads.keys() & names:
                    f = np.zeros(6)
                    mj.mj_contactForce(model, data, n, f)
                    loads[key] += f[0]
        for key, v in zip(
            log,
            [
                data.site_xpos,
                data.qpos[adr],
                data.qvel[va],
                data.qfrc_applied[va],
                data.geom_xpos,
                data.geom_xmat.reshape(-1, 3, 3),
                loads["seat"],
                loads["floor"],
                data.subtree_com[model.body("base").id],
            ],
        ):
            log[key].append(np.copy(v))
    return dict(
        **{k: np.array(v) for k, v in log.items()},
        t=t,
        effort_limit=limit,
        q_target=cmd,
        dof_names=np.array(DOF_IDS),
        joint_names=np.array([model.site(i).name for i in range(model.nsite)]),
        part_names=np.array([model.geom(i).name for i in range(model.ngeom)]),
        person=model.geom_bodyid != 0,
        box=model.geom_type == mj.mjtGeom.mjGEOM_BOX,
        size=model.geom_size.copy(),
        color=model.geom_rgba[:, :3].copy(),
        intervals=np.array(
            []
            if c.movement == "idle" or c.freeze_subject
            else [[0.1 * c.seconds, 0.9 * c.seconds]]
        ).reshape(-1, 2),
        posture=np.array("seated" if sitting else "standing"),
    )
