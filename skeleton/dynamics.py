"""Free-base movement simulation. No root motor, pose overwrite or applied force."""

from slr.motion import DOF_IDS, make_model
from slr.targets import SEATED
from slr.examples import preset
from xml.etree.ElementTree import SubElement, tostring
import mujoco as mj
import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import CubicSpline

SIDES = ["l", "r"]


def build(c, act="motor", extended=False):
    seated = c.movement in SEATED
    xml = make_model(c, seated, xml_only=True)
    for j in xml.iter("joint"):
        if j.get("name").startswith("root."):
            j.set("damping", "0")
            j.set("armature", "0")
            j.attrib.pop("range", None)
    for side in SIDES:
        hip = xml.find(f".//body[@name='thighbody_{side}']")
        hip.insert(0, SubElementPlaceholder(f"hip_{side}.yaw", "0 1 0", "-45 45"))
        sh = xml.find(f".//body[@name='shinbody_{side}']")
        sh.remove(sh.find(f"geom[@name='shoe_{side}']"))
        sh.remove(sh.find(f"site[@name='toe_{side}']"))
        foot = SubElement(sh, "body", name="foot_" + side, pos="0 -.34 0")
        foot.append(SubElementPlaceholder(f"ankle_{side}.pitch", "1 0 0", "-60 60"))
        foot.append(SubElementPlaceholder(f"ankle_{side}.roll", "0 0 1", "-50 50"))
        SubElement(
            foot,
            "geom",
            name="shoe_" + side,
            pos="0 -.026 .028",
            type="box",
            size=".054 .028 .114",
            mass=".7",
            contype="2",
            conaffinity="1",
            friction="1.15 .02 .003",
            solref=".009 1",
            solimp=".96 .995 .001",
        )
        SubElement(foot, "site", name="toe_" + side, pos="0 -.038 .135", size=".002")
    if seated:
        cushion = xml.find(".//geom[@name='pelvis']")
        cushion.set("type", "box")
        cushion.set("size", ".113 .080 .077")
        # Move the seat forward edge behind the dropping thigh. Feet sit flat.
        xml.find(".//geom[@name='seat']").set("size", ".27 .035 .143")
    if extended:
        from robust.control import augment

        augment(xml)
    opt = xml.find("option")
    opt.set("timestep", ".002")
    opt.set("cone", "elliptic")
    opt.set("impratio", "5")
    for j in xml.iter("joint"):
        name = j.get("name")
        if not name.startswith("root."):
            j.set(
                "damping",
                "1.2" if name.startswith(("hip", "knee", "ankle", "spine")) else ".24",
            )
    acts = SubElement(xml, "actuator")
    for j in xml.iter("joint"):
        name = j.get("name")
        base = name.split(".")[0].split("_")[0]
        if base == "root":
            continue
        lim = dict(
            spine=140,
            neck=15,
            hip=120,
            knee=120,
            ankle=75,
            wrist=6,
            shoulder=42,
            elbow=23,
        )[base]
        if act == "motor":
            SubElement(acts, "motor", joint=name, name=name, ctrlrange=f"{-lim} {lim}")
        elif act == "muscle":
            lo, hi = np.deg2rad(list(map(float, j.get("range").split())))
            for sign in [1, -1]:
                arm = 0.035 * sign
                a, b = sorted([lo * arm, hi * arm])
                SubElement(
                    acts,
                    "muscle",
                    joint=name,
                    name=name + ("_neg" if sign == 1 else "_pos"),
                    gear=str(arm),
                    lengthrange=f"{a} {b}",
                    range=".80 1.2",
                    force=str(lim / 0.035 * 1.55),
                    lmin=".4",
                    lmax="1.6",
                    fpmax=".25",
                    vmax="13",
                    timeconst=".009 .021",
                    ctrlrange="0 1",
                )
        else:
            raise ValueError(act)
    return mj.MjModel.from_xml_string(tostring(xml, encoding="unicode"))


def SubElementPlaceholder(name, axis, limit):
    from xml.etree.ElementTree import Element

    return Element(
        "joint", name=name, axis=axis, range=limit, armature=".025", damping="1"
    )


def smooth(u):
    x = u.clip(0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def plan(m, c, steps=6, stride=0.22, period=0.62, adaptive=False, style=None, draw=0):
    """Preview a center of mass path by solving the linear inverted pendulum boundary problem."""
    t = np.arange(-1.0, c.seconds + 1.001, 0.005)
    P = np.zeros((len(t), 2, 3))
    P[:, :, 0] = [0.09, -0.09]
    P[:, :, 1] = 0.05385
    share = np.full(len(t), 0.5)
    if c.movement == "walk":
        start = (c.seconds - steps * period) * 0.5
        for i in range(steps):
            a = i % 2
            u = (t - start - i * period) / period
            P[:, a, 2] += (
                stride * (1 if i in (0, steps - 1) else 2) * smooth((u - 0.13) / 0.74)
            )
            P[:, a, 1] += 0.050 * np.sin(np.pi * np.clip((u - 0.13) / 0.74, 0, 1)) ** 2
            share += (a - 0.5) * (smooth(u / 0.18) - smooth((u - 0.82) / 0.18))
    if c.movement in SEATED:
        P[:, :, 2] = np.sqrt(0.36**2 - (0.485 - 0.05385 - 0.34) ** 2)
    cop = P[:, 0] * share[:, None] + P[:, 1] * (1 - share[:, None])
    cop[:, 2] += 0.025
    r = 0.77 / 9.81 / 0.005**2
    a = np.ones((3, len(t))) * -r
    a[1, :] = 1 + 2 * r
    a[1, 0] = a[1, -1] = 1 + r
    com = solve_banded((1, 1), a, cop)
    com[:, 1] = 0.72
    if c.movement == "walk":
        com[:, 1] += (
            0.009 * np.sin(np.pi * np.clip((t - start) / period, 0, steps)) ** 2
        )
        if adaptive:
            # Give the stance leg enough flexion to avoid the straight-knee singularity.
            drop = max(0, 0.45 * (stride - 0.205)) + 0.21 * max(0.62 - period, 0.0)
            com[:, 1] -= (
                drop
                * smooth((t - start + 0.44) / 0.44)
                * smooth((start + period * steps + 0.44 - t) / 0.44)
            )
    from noise.driver import command

    up = np.zeros((len(t), m.nv))
    if style and style.startswith("bio_"):
        from robust.control import drive, EXTRA

        tc, q = drive(c, DOF_IDS, 0.72, style, draw)
        for j, n in enumerate(EXTRA):
            up[:, m.joint(n).id] = CubicSpline(tc, q[:, -4 + j], bc_type="clamped")(
                np.clip(t, tc[0], tc[-1])
            )
    else:
        tc, q = command(c, DOF_IDS, 0.72, style, draw)
    for j, n in enumerate(DOF_IDS[6:22]):
        up[:, m.joint(n).id] = CubicSpline(tc, q[:, j + 6], bc_type="clamped")(
            np.clip(t, tc[0], tc[-1])
        )
    if c.movement == "walk":
        v = np.clip((t - start) / period, 0, steps)
        swing = np.cos(np.pi * v) * smooth(v) * smooth(steps - v)
        for k, side in enumerate(SIDES):
            up[:, m.joint("shoulder_" + side + ".flexion").id] = (
                0.06 + (0.27 if k == 0 else -0.27) * swing
            )
            up[:, m.joint("shoulder_" + side + ".abduction").id] = 0.14
            up[:, m.joint("elbow_" + side + ".flexion").id] = (
                0.37 + (0.11 if k == 0 else -0.11) * swing
            )
        up[:, m.joint("spine.yaw").id] = 0.09 * swing
    if c.movement in SEATED:
        com[:] = [0, 0.4845, 0]
        if adaptive and c.movement == "rock":
            up[:, m.joint("spine.pitch").id] += np.deg2rad(
                min(11, max(0, c.amplitude - 13) * 1.12)
            )
    pack = np.c_[com, P.reshape(len(t), 6), share, up]
    return CubicSpline(t, pack)


def init(m, d, c):
    seat = c.movement in SEATED
    d.qpos[1] = 0.485 if seat else 0.72
    for side in SIDES:
        if seat:
            hip = np.arccos((0.485 - 0.05385 - 0.34) / 0.36)
            knee = hip
        else:
            knee = np.arccos(
                ((0.72 - 0.05385) ** 2 - 0.36**2 - 0.34**2) / (2 * 0.36 * 0.34)
            )
            hip = np.arctan2(0.34 * np.sin(knee), 0.36 + 0.34 * np.cos(knee))
        for n, z in [
            ("hip_" + side + ".flexion", hip),
            ("knee_" + side + ".flexion", knee),
            ("ankle_" + side + ".pitch", hip - knee),
        ]:
            d.qpos[m.joint(n).id] = z


class Robot:
    def __init__(
        self,
        c,
        act="motor",
        steps=6,
        stride=0.22,
        period=0.62,
        adaptive=False,
        toe=False,
        style=None,
        draw=0,
    ):
        assert c.scale == 1
        self.c = c
        self.act = act
        self.adaptive = adaptive
        self.toe = toe
        self.extended = bool(style and style.startswith("bio_"))
        m = self.m = build(c, act, self.extended)
        d = self.d = mj.MjData(m)
        self.seat = c.movement in SEATED
        self.names = [m.joint(i).name for i in range(m.njnt)]
        self.upper = np.array([m.joint(n).id for n in DOF_IDS[6:22]])
        if self.extended:
            from robust.control import EXTRA

            self.upper = np.r_[self.upper, [m.joint(n).id for n in EXTRA]]
            assert (
                list(m.actuator_trnid[::2, 0]) == list(range(6, m.nv))
                if act == "muscle"
                else True
            )
        self.lower = np.setdiff1d(np.arange(m.nv), self.upper)
        self.foot = [m.body("foot_" + s).id for s in SIDES]
        self.f = plan(m, c, steps, stride, period, adaptive, style, draw)
        init(m, d, c)
        d.qpos[self.upper] = self.f(0)[10 + self.upper]
        mj.mj_forward(m, d)
        self.rest = d.qpos.copy()
        self.M = np.empty((m.nv, m.nv))
        self.J = np.zeros((18, m.nv))
        self.J[2:6, 2:6] = np.eye(4)
        self.C = np.empty((3, m.nv))
        self.D = np.empty((6, m.nv))
        self.u = np.zeros(m.nv)
        self.cprev = None
        self.G = np.zeros((6, 6))
        self.mass = m.body_mass.sum()
        self.speed = np.array(
            [
                dict(
                    root=20,
                    hip=45,
                    knee=45,
                    ankle=38,
                    spine=33,
                    neck=37,
                    shoulder=37,
                    elbow=40,
                    wrist=45,
                )[n.split(".")[0].split("_")[0]]
                for n in self.names
            ]
        )
        if self.seat:
            self.speed = self.speed * 0.67
        self.last = np.zeros(m.nu)
        self.torque = np.zeros(m.nv - 6)

    def control(self, ref, vel, acc):
        m, d = self.m, self.d
        mj.mj_forward(m, d)
        q = d.qpos
        v = d.qvel
        mj.mj_fullM(m, d, self.M)
        b = d.qfrc_bias - d.qfrc_passive
        u = self.u
        desired = ref[10:].copy()
        u[:] = (
            acc[10:]
            + self.speed**2 * (desired - q)
            + 1.86 * self.speed * (vel[10:] - v)
        )
        if self.seat:
            J = self.J
            J[:6, :] = np.eye(6, m.nv)
            rhs = np.zeros(18)
            rhs[:3] = 150 * (ref[:3] - q[:3]) - 24 * v[:3]
        else:
            J = self.J
            mj.mj_jacSubtreeCom(m, d, self.C, 1)
            J[0] = self.C[0]
            J[1] = self.C[2]
            J[2] = np.eye(1, m.nv, 1)[0]
            rhs = np.zeros(18)
            rhs[:3] = (
                acc[:3]
                + np.array([100, 350, 100])
                * (ref[:3] - [d.subtree_com[1, 0], q[1], d.subtree_com[1, 2]])
                + np.array([19, 35, 19])
                * (vel[:3] - [self.C[0] @ v, v[1], self.C[2] @ v])
            )
            if self.cprev is not None:
                rhs[:3:2] -= ((self.C - self.cprev) @ v)[::2] / m.opt.timestep
            self.cprev = self.C.copy()
            rhs[:3] = rhs[[0, 2, 1]]
        rhs[3:6] = (
            (-160 * q[3:6] - 18 * v[3:6])
            if self.seat
            else (-480 * q[3:6] - 42 * v[3:6])
        )
        for k, id in enumerate(self.foot):
            j = 6 + k * 6
            r = 3 + 3 * k
            mj.mj_jacBody(m, d, J[j : j + 3], J[j + 3 : j + 6], id)
            mj.mj_jacDot(m, d, self.D[:3], self.D[3:], d.xpos[id], id)
            rot = d.xmat[id].reshape(3, 3)
            angles = 0.5 * (rot - rot.T)[[2, 0, 1], [1, 2, 0]]
            rhs[j : j + 3] = (
                acc[r : r + 3]
                + 1400 * (ref[r : r + 3] - d.xpos[id])
                + 68 * (vel[r : r + 3] - J[j : j + 3] @ v)
            )
            rhs[j + 3 : j + 6] = -1100 * angles - 61 * (J[j + 3 : j + 6] @ v)
            if self.toe and self.c.movement == "walk":
                # Pitch the toes down during swing. Return level before accepting weight.
                z = ref[r + 1] - 0.05385
                f = 78.0
                rhs[j + 3] += f * (
                    2 * z * acc[r + 1]
                    + 2 * vel[r + 1] ** 2
                    + 122 * z * vel[r + 1]
                    + 1100 * z * z
                )
            rhs[j : j + 6] -= self.D @ v
        u[self.lower] = np.linalg.solve(
            J[:, self.lower], rhs - J[:, self.upper] @ u[self.upper]
        )
        # Ground wrench distributed over the scheduled foot or feet.
        net = self.M @ u + b
        share = ref[9]
        G = share * J[6:12] + (1 - share) * J[12:]
        if self.seat:
            H = np.zeros((3, m.nv))
            mj.mj_jac(
                m,
                d,
                H,
                None,
                np.ascontiguousarray(q[:3] + [0, -0.08, 0]),
                m.body("base").id,
            )
            stacked = np.vstack([J[6:9], J[12:15], H])
            loads = np.linalg.lstsq(stacked[:, :6].T, net[:6], rcond=None)[0]
            if self.adaptive:
                # Cap the planned shear by each foot's estimated friction budget.
                # A finite seat patch can carry a residual pitch moment.
                for k in (0, 3):
                    loads[k + 1] = max(14, loads[k + 1])
                    loads[k : k + 3 : 2] = np.clip(
                        loads[k : k + 3 : 2], -0.58 * loads[k + 1], 0.58 * loads[k + 1]
                    )
            tor = net[6:] - stacked[:, 6:].T @ loads
        else:
            wr = np.linalg.solve(G[:, :6].T, net[:6])
            tor = net[6:] - G[:, 6:].T @ wr
        self.torque = tor
        if self.act == "motor":
            d.ctrl[:] = np.clip(
                tor, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
            )
        else:
            self.excite(tor)

    def excite(self, tor):
        d = self.d
        # Reduce each antagonistic pair to its active force coefficients and passive bias.
        gain = self.gaindata()
        u = tor - gain[:, 2]
        t = np.stack(
            [(-u).clip(min=0) / gain[:, 0], u.clip(min=0) / gain[:, 1]], axis=1
        )
        if self.extended:
            # Add the same small opposing torque on both sides without changing target net torque.
            reserve = np.maximum(0, (1 - t) * gain[:, :2]).min(1)
            cocontraction = np.minimum(reserve, 0.024 * gain[:, :2].min(1))
            t += cocontraction[:, None] / gain[:, :2]
        tg = np.clip(t.ravel(), 0, 1)
        z = tg - d.act
        tc = np.where(z > 0, 0.009 * (0.5 + 1.5 * d.act), 0.021 / (0.5 + 1.5 * d.act))
        d.ctrl[:] = np.clip(d.act + z * tc / 0.004, 0, 1)

    def gaindata(self):
        m, d = self.m, self.d
        a = m.actuator_gainprm
        g = np.array(
            [
                mj.mju_muscleGain(x, y, l, k, r[:9])
                for x, y, l, k, r in zip(
                    d.actuator_length,
                    d.actuator_velocity,
                    m.actuator_lengthrange,
                    m.actuator_acc0,
                    a,
                )
            ]
        )
        p = np.array(
            [
                mj.mju_muscleBias(x, l, k, r[:9])
                for x, l, k, r in zip(
                    d.actuator_length, m.actuator_lengthrange, m.actuator_acc0, a
                )
            ]
        )
        return np.c_[
            np.maximum(0.001, -g.reshape(-1, 2) * 0.035), 0.035 * (p[::2] - p[1::2])
        ]

    def run(self, verbose=False):
        m, d = self.m, self.d
        dt = m.opt.timestep
        log = []
        ts = np.arange(-400, round(self.c.seconds / dt)) * dt
        refs, vels, accs = [self.f(ts, i) for i in range(3)]
        for j, (t, r, v, a) in enumerate(zip(ts, refs, vels, accs)):
            self.control(r, v, a)
            if verbose and j % 100 == 0:
                print(
                    round(t, 2),
                    d.qpos[:6].round(3),
                    d.xpos[self.foot][:, 1:].round(2).ravel(),
                    abs(self.torque).max().round(1),
                    d.ncon,
                )
            if (
                np.linalg.norm(d.qpos[4:6]) > np.deg2rad(35)
                or d.qpos[1] < (0.29 if self.seat else 0.44)
                or not np.isfinite(d.qpos).all()
            ):
                break
            if t >= 0:
                force = np.zeros(3)
                for n in range(d.ncon):
                    ct = d.contact[n]
                    names = [m.geom(int(k)).name for k in ct.geom]
                    for k, g in enumerate(["shoe_l", "shoe_r", "seat"]):
                        if g in names:
                            w = np.empty(6)
                            mj.mj_contactForce(m, d, n, w)
                            force[k] += w[0]
                log.append(
                    [
                        t,
                        d.qpos.copy(),
                        d.qvel.copy(),
                        d.ctrl.copy(),
                        d.act.copy(),
                        d.qfrc_actuator.copy(),
                        d.subtree_com[1].copy(),
                        d.xpos[self.foot].copy(),
                        force,
                        r.copy(),
                        d.qfrc_applied.copy(),
                        d.xfrc_applied.copy(),
                    ]
                )
            mj.mj_step(m, d)
        return dict(
            zip(
                "time q v ctrl activation tau com feet support ref applied external".split(),
                [np.asarray(x) for x in zip(*log)],
            )
        )


if __name__ == "__main__":
    import sys

    r = Robot(preset(sys.argv[1]), sys.argv[2])
    x = r.run(True)
    print(len(x.get("time", [])))
