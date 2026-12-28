"""Generate a reach, slide, release, regrasp and carry plan from geometry.

The local table x axis points inward, y runs along its edge. The right hand
follows Cartesian waypoints with a seven-axis inverse kinematics solve, then
T800 joint feedback tracks a spline. Only the final approach to the food is
updated from the head camera. The two shafts remain free at every timestep.
"""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from chop_chain import connect
from chop_model import model, rod
from chop_pickup_grip import PalmPads, contact_target, posture, yaw
from chop_plan import retarget, smooth
from chop_trial import motion
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares as lq
from scipy.spatial.transform import Rotation as Rot
from t800_model import text
from t800_plan import Planner, defaults
from t800_trial import AR, HAND

FACETS_MM = (4.35, 2.25, -3.0, 66.0)
SLIDE_MU = 0.25
OFFSET = (6.0, -5.0, 4.0)


def quat(R):
    return Rot.from_matrix(R).as_quat(scalar_first=True)


def scene(edge, B, food, visual=False, *, mu=SLIDE_MU, facets=FACETS_MM, as_xml=False):
    """The table supports the shafts. A rounded square band resists rolling."""
    root = model(True, visual, table=edge, target=food, as_xml=True)
    geom = root.find(".//geom[@name='table']")
    geom.set("size", text([0.195, 0.326, 0.018]))
    geom.set("pos", text(edge + B @ [0.195, 0.038, -0.018]))
    geom.set("quat", text(quat(B)))
    geom.set("priority", "2")
    geom.set("condim", "6")
    geom.set("friction", text([mu, 0.0007, 0.00012]))
    root.find(".//geom[@name='morsel']").set("priority", "3")
    if facets is not None:
        rounded_section(root, *np.asarray(facets) * 0.001)
    if as_xml:
        return root
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.neq == m.nsensor == 0 and m.nu == 58
    return m


def rounded_section(root, rad, r, z0, z1):
    # A single rigid body with two collision shapes. Total mass stays 8.5 g.
    pts = []
    for z in (z0, z1):
        for j in range(4):
            for a in np.linspace(0, 90, 5):
                pts.append(
                    yaw(j * 90)
                    @ np.r_[
                        rad - r + r * np.cos(np.deg2rad(a)),
                        rad - r + r * np.sin(np.deg2rad(a)),
                        z,
                    ]
                )
    ET.SubElement(
        root.find("asset"), "mesh", name="square", vertex=text(np.array(pts).ravel())
    )
    for i in ["near", "far"]:
        body = root.find(".//body[@name='" + i + "']")
        geom = body.find("geom")
        geom.set("mass", "0.0079")
        extra = ET.SubElement(body, "geom", **dict(geom.attrib))
        del extra.attrib["size"]
        extra.set("mesh", "square")
        extra.set("type", "mesh")
        extra.set("mass", "0.0006")
        extra.set("name", "facet_" + i)


class Solver:
    def __init__(self, m):
        self.m = m
        self.p = Planner(m, "walk")
        self.lo, self.hi = m.jnt_range[AR].T.copy()
        self.lo += 0.035
        self.hi -= 0.035
        self.hi[1] = 0.23
        self.jac = np.zeros((6, m.nv))
        self.init = np.array([-0.16, -0.44, 0.005, -1.2, 1.25, 0.0, 0.0])
        self.pen = np.array([0.25, 0.31, 0.27, 0.1, 0.17, 0.75, 0.38])

    def fk(self, q):
        return self.p.fk(q)

    def solve(self, p, R, ref=None, reg=0.2):
        if ref is None:
            ref = self.init
        init = ref
        P = self.p
        J = np.empty((13, 7))
        J[6:] = np.diag(self.pen * reg)

        def fun(q):
            x, B = P.fk(q)
            mj.mj_comPos(self.m, P.d)
            mj.mj_jacBody(self.m, P.d, self.jac[:3], self.jac[3:], P.k)
            J[:6, :] = self.jac[:, AR]
            J[:3] *= 100
            J[3:6] *= 12
            return np.r_[
                100 * (x - p),
                12 * Rot.from_matrix(B @ R.T).as_rotvec(),
                self.pen * reg * (q - ref),
            ]

        r = lq(
            fun,
            init,
            jac=lambda x: J.copy(),
            bounds=(self.lo, self.hi),
            max_nfev=26,
            ftol=1e-7,
            gtol=1e-8,
        )
        return r.x, np.linalg.norm(r.fun[:6])


def path(ik, clock, pos, orient, head, ref=None):
    knots = defaults(ik.m, len(clock))
    q = ref if ref is not None else ik.init
    err = []
    for i, (p, R) in enumerate(zip(pos, orient)):
        if i == 0:
            ref, e = ik.solve(p, R, ref=ref, reg=0.28)
            q = ref
        if (
            not i
            or not np.array_equal(p, pos[i - 1])
            or not np.array_equal(R, orient[i - 1])
        ):
            q, e = ik.solve(p, R, ref=q, reg=0.015)
            err.append(e)
        knots[i, AR] = q
        knots[i, ik.p.head] = head if np.ndim(head) == 1 else head[i]
    spline = CubicSpline(clock * 0.001, knots, bc_type="clamped")
    t = np.arange(clock[-1] + 1) * 0.001
    plan = np.stack([spline(t, j) for j in range(3)])
    if max(err) > 0.01:
        raise ValueError(f"Unreachable wrist pose ({max(err):.5g})")
    return plan


class Bench:
    def __init__(self, *, mu=SLIDE_MU, facets=FACETS_MM, grip=None):
        self.gap = 42.0
        self.center = np.array([0.44, -0.34, 1.071])
        self.B = yaw(-60.0)
        self.edge = self.center - self.B[:, 0] * (0.102 - 0.001 * 92.0)
        self.s, self.x, self.F, self.ctrl, self.mid, self.q, self.off, self.flat = (
            posture() if grip is None else grip
        )
        self.R = self.B @ self.F
        self.c0 = self.center + [0.0, 0.0, 0.004]
        self.flatpos = self.c0 - self.R @ self.mid * 0.001
        self.food = np.r_[0.456, -0.478, self.center[2] + 0.012]
        self.facets = facets
        self.m = scene(self.edge, self.B, self.food, mu=mu, facets=facets)
        self.ik = Solver(self.m)
        self.look = self.ik.p.point(self.center)
        self.focus = self.ik.p.point(self.food)
        self.radius = 0.004 if facets is None else facets[0] * 0.001
        self.c0[2] += self.radius - 0.004
        self.flatpos[2] += self.radius - 0.004
        self.Z = yaw(-6.0) @ self.ctrl["Z"]
        self.workR = yaw(-6.0) @ self.ctrl["R"]
        self.goal = self.food + [0.08, 0.114, 0.0]
        self.pt = self.food - self.Z @ (self.ctrl["tip"][0] + [0.0, 17.0, 4.5]) * 0.001
        self.approach_shift = np.array([0.0, 0.0, 0.062])

    def visual(self):
        return scene(
            self.edge,
            self.B,
            self.food,
            True,
            facets=self.facets,
            mu=float(self.m.geom("table").friction[0]),
        )

    def initial(
        self, plan, q, offset=OFFSET, sticks=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    ):
        """Initial poses only. Per-shaft perturbations are axial mm, lateral mm and yaw degrees."""
        d = mj.MjData(self.m)
        d.qpos[:58] = plan[0, 0]
        d.qpos[HAND] = q
        for j, (dx, dy, angle) in enumerate(sticks):
            pos = (
                self.c0
                + self.B @ (np.r_[104.0 + dx, self.gap * (j - 0.5) + dy, 0.0]) * 0.001
            )
            a = self.B[:, 0] if not angle else yaw(angle) @ self.B[:, 0]
            d.qpos[58 + j * 7 : 65 + j * 7] = rod(pos, a)
        d.qpos[72:79] = np.r_[
            self.food + [offset[0] * 0.001, offset[1] * 0.001, 0.0],
            quat(yaw(offset[2]) @ self.Z),
        ]
        mj.mj_forward(self.m, d)
        return d

    def slide(self):
        """Press the index and ring pads down, pull them back and unload gradually."""
        pads = PalmPads()
        q, local, mid, u = pads.design(self.gap)
        R = self.B @ local
        clock = np.arange(0, 2301, 20)
        drive = 0.5 - 2 * (self.c0[2] - self.center[2] - 0.004) * 1000
        ctrl = np.zeros((len(clock), 3))
        ctrl[:, 0] = 114.0 + 33.0 - 104.0 * smooth((clock - 660) / 900.0)
        ctrl[:, 2] = (
            58.0
            - (drive + 50.0) * smooth((clock - 100) / 465.0)
            + (drive + 52.0) * smooth((clock - 1660) / 485.0)
        )
        pos = self.edge + (ctrl - mid) @ self.B.T * 0.001
        look = self.ik.p.point(self.edge + self.B @ [0.125, 0.0, 0.008])
        plan = path(self.ik, clock, pos, np.broadcast_to(R, (len(clock), 3, 3)), look)
        t = np.arange(0.0, 2300.0, 2.0)
        normal = 0.9 * (smooth((t - 540.0) / 132.0) - smooth((t - 1580.0) / 103.0))
        shear = (
            0.3
            * (0.9 + 0.083)
            * (smooth((t - 637.0) / 138.0) - smooth((t - 1430.0) / 192.0))
        )
        loads = np.c_[shear, np.zeros_like(shear), normal]
        hand = u + (loads @ contact_target(pads, q, local)).repeat(4, 0)
        return plan, hand, q

    def approach(self):
        """Thread the hanging handles into the open hand before closing and lifting."""
        tick = np.arange(0, 2461, 20)
        shut = smooth((tick - 850.0) / 510.0)
        rise = smooth((tick - 1620.0) / 700.0)
        dpos = (1.0 - shut[:, None]) * self.off + np.array([0.0, 0.0, 93.0]) * rise[
            :, None
        ]
        dpos[:, 0] -= (1.0 - smooth(tick / 800.0)) * 125.0
        pos = self.flatpos + dpos @ self.B.T * 0.001
        plan = path(
            self.ik, tick, pos, np.broadcast_to(self.R, (len(tick), 3, 3)), self.look
        )
        t = np.arange(0, 2460, 2)
        self.s.m.opt.gravity[:] = -9.81 * self.F[2]
        self.s.d.qpos[:22] = self.q
        mj.mj_forward(self.s.m, self.s.d)
        origin = self.q + self.s.d.qfrc_bias[:22] / self.s.m.actuator_gainprm[:, 0]
        preload = self.flat - self.x[:22]
        hand = (
            origin
            + (self.x[:22] - origin) * smooth((t - 850) / 510)[:, None]
            + preload * smooth((t - 1180) / 300)[:, None]
        )
        return plan, hand.clip(self.ctrl["lo"], self.ctrl["hi"]).repeat(4, axis=0)

    def turn(self, app):
        q, _ = self.ik.solve(self.pt + self.approach_shift, self.workR)
        q, _ = self.ik.solve(
            self.pt + self.approach_shift, self.workR, ref=q, reg=0.004
        )
        plan = np.zeros((3, 1421, 58))
        plan[0] = defaults(self.m, 1421)
        plan[0][:, self.ik.p.head] = self.focus
        plan[0][:, AR] = q
        plan = connect(app[0], plan, 1420)
        w = smooth((np.arange(0, 1420, 2) - 80) / 1220.0)[:, None]
        hand = app[1][-1] * (1 - w) + self.ctrl["u"] * w
        return plan, hand.clip(self.ctrl["lo"], self.ctrl["hi"]).repeat(4, axis=0)

    def sequence(self):
        drag, hand, q = self.slide()
        app = self.approach()
        w = smooth((np.arange(0, 1700, 2) - 500) / 1000.0)[:, None]
        bridge = (
            connect(drag, app[0], 1700),
            (hand[-1:] * (1 - w) + app[1][:1] * w).repeat(4, 0),
        )
        turn = self.turn(app)
        return q, {
            "slide": (drag, hand),
            "reposition": bridge,
            "pickup": app,
            "turn": turn,
        }

    def transfer(self, turn, move=(0.7, 5.3, 3.4), lay=(2.8, 9.88, 3.4), lower=0.84):
        tick = np.arange(0, 4421, 20)
        x = smooth((tick - 1820) / 1100)
        t = smooth((tick - 180) / 650.0)
        back = smooth((tick - 2730) / 720)
        retire = smooth((tick - 3760) / 620)
        z = (
            78.0 * smooth((tick - 1300) / 690)
            - (78.0 + lower) * back
            + (59.0 + lower) * retire
        )
        pos = (
            self.pt
            + (1.0 - t[:, None]) * self.approach_shift
            + x[:, None] * (self.goal - self.food)
        )
        pos += (
            (t[:, None] * move + x[:, None] * (np.array(lay) - move)) @ self.Z.T * 0.001
        )
        pos[:, 2] += z * 0.001
        R = np.broadcast_to(self.workR, (len(tick), 3, 3))
        return path(self.ik, tick, pos, R, self.focus, ref=turn[0, -1, AR])

    def aim(self, plan, read):
        delta = (read["center"] - self.food)[:2]
        turn = read["yaw_deg"]
        return retarget(
            self.m,
            plan,
            delta,
            drop=(0.0, 0.0),
            yaw=turn if abs(turn) > 1.0 else 0.0,
            pickup=self.food,
            block_shift=delta,
            travel=self.goal - self.food,
            release_yaw=0.0,
        )

    def close(self, ring_gain=1.0):
        """Preload compensation in mrad. Fade the corrections out for release."""
        c = self.ctrl
        ctrl = motion(
            c,
            (0.97, 0.15, 0.12, 5.0 * 0.001),
            True,
            np.array([-0.02, 0.015, 0.01]) * 0.47,
        )
        t = np.arange(0, 4420, 2)
        amp = (
            smooth((t - 845.0) / 618.0) * (1.0 - smooth((t - 2850.0) / 690.0))
        ).repeat(4)
        for k, v in zip(
            (13, 15, 14, 1, 2, 9),
            (-6.450036, -24.383255, 8.797766, -2.775122, -1.888675, -3.186984),
            strict=True,
        ):
            ctrl[:, k] += 0.001 * v * amp
        s = (
            smooth((t - 2640.0) / 570.0) * (1.0 - smooth((t - 3650.0) / 310.0))
        ).repeat(4)
        ctrl[:, 1] += 3.0 * 0.001 * s
        ctrl[:, 13] += 5.0 * 0.001 * s
        ctrl = ctrl.clip(c["lo"], c["hi"])
        amp = (
            smooth((t - 760.0) / 700.0) * (1.0 - smooth((t - 2480.0) / 640.0))
        ).repeat(4)
        for k, v in [(13, -13.0), (14, 9.0), (15, -40.0)]:
            ctrl[:, k] += ring_gain * v * 0.001 * amp
        return ctrl
