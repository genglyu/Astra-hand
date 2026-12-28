"""Solve a static hand contact problem and a small no-slip closing motion.

Coordinates in the nonlinear fit are joint angles (rad), two shaft centers
(mm), and two 3-vector directions. The contact solve uses SI units. The saved
grasp is one solution of the geometric search. Fit and control use only the
unmounted Wave model, with exactly the same contact geometry as the full rig.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from chop_model import MASS, NAMES, ROOT, WEIGHT, model, rod
from demo import WAVE, constants
from scipy.optimize import least_squares, nnls
from scipy.spatial.transform import Rotation

GRIP = ROOT / "controls/chop.npz"
TAIL_GRIP = ROOT / "controls/chop_tail.npz"
G = 9.81


def state(x):
    return np.r_[
        x[:22], rod(x[22:25] * 0.001, x[25:28]), rod(x[28:31] * 0.001, x[31:34])
    ]


@lru_cache
def firmware():
    vendor = WAVE / "W01_firmware_joint_limits"
    return constants(vendor / "joint_soft_limits.py"), constants(
        vendor / "firmware_lookup_tables.py"
    )


def bounds(m, base, pad=0.018):
    soft, tables = firmware()
    lower, upper = [
        np.asarray(soft["HAND_SOFT_LIMIT_" + k]).copy() for k in ("LOWER", "UPPER")
    ]
    for j in (1, 3, 6, 10, 14, 19):
        table = np.asarray(tables[m.joint(j).name[6:-3].upper() + "_SIDE_LOOKUP_TABLE"])
        x = np.degrees(base[j - 1] + np.linspace(-pad, pad, 5))
        grid = np.arange(len(table)) - 49
        lower[j] = max(lower[j], np.max(np.interp(x, grid, table[:, 0])))
        upper[j] = min(upper[j], np.min(np.interp(x, grid, table[:, 1])))
    return lower + 0.0001, upper - 0.0001


# Index proximal and distal. Middle fingertip + thumb pad. Lower rests on palm, ring, thumb.
GROUPS = (
    [7, 13, 19],
    [30, 34, 35],
    [88, 93, 94],
    [47, 48],
    [57, 58],
    [70, 75, 76],
    [39, 40],
)
BASE_NORMALS = np.array(
    [
        [-0.66, -0.74, 0.02],
        [0.64, 0.75, -0.1],
        [-0.7, -0.68, 0.19],
        [-0.52, -0.8, 0.28],
        [0.36, 0.75, 0.54],
        [-0.48, -0.78, 0.4],
        [0.31, 0.09, -0.94],
    ]
)


def normalize(x):
    return x / np.linalg.norm(x)


def skew(x):
    a, b, c = x
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])


class Fit:
    def __init__(self, m=None, groups=GROUPS):
        self.m = m = model() if m is None else m
        self.d = mj.MjData(m)
        self.groups = groups
        self.ids = [m.geom("bamboo_" + k).id for k in NAMES]
        self.g = m.geom_bodyid
        self.sigma = np.r_[
            0.28,
            0.165,
            0.31,
            0.22,
            0.48,
            np.tile([0.31, 0.15, 0.49, 0.42], 3),
            0.13,
            0.27,
            0.16,
            0.36,
            0.38,
            np.tile([16.0, 15.0, 18.0, 0.16, 0.18, 0.185], 2),
        ]
        self.lo = np.r_[
            m.jnt_range[:22, 0] + 0.003,
            [39, -25, 66, 0.32, -0.92, 0.06, 47, -5, 89, 0.43, -0.9, -0.08],
        ]
        self.hi = np.r_[
            m.jnt_range[:22, 1] - 0.003,
            [93, 28, 127, 0.98, -0.15, 0.84, 99, 42, 146, 1.1, -0.12, 0.7],
        ]
        self.lo[:22] = np.maximum(
            self.lo[:22],
            np.r_[
                1.0,
                -0.27,
                0.0,
                -0.25,
                0.01,
                0.23,
                -0.25,
                0.26,
                0.065,
                0.24,
                -0.215,
                0.2,
                0.12,
                0.26,
                -0.22,
                0.54,
                0.19,
                0.01,
                0.38,
                -0.215,
                0.39,
                0.12,
            ],
        )
        self.hi[:22] = np.minimum(
            self.hi[:22],
            np.r_[
                1.809,
                0.26,
                1.085,
                0.255,
                1.39,
                1.25,
                0.13,
                1.645,
                1.25,
                1.27,
                0.196,
                1.64,
                1.23,
                1.34,
                0.19,
                1.62,
                1.26,
                0.233,
                1.31,
                0.215,
                1.635,
                1.27,
            ],
        )
        self.mat = np.zeros((2, 3, m.nv))
        self.ft = np.zeros(6)
        self.k = [0, 0, 0, 1, 1, 1, 1]
        self.target_ids = np.full(7, -1, dtype=int)
        self.forces = np.zeros((7, 7))
        self.U = np.zeros((m.nv, 34))
        self.U[:22, :22] = np.eye(22)
        self.bodies = np.array([m.geom_bodyid[g] for g in self.ids])

    def diff(self, a, b, f, n):
        # Relative motion of b away from a at world point f, in mm.
        mj.mj_jac(self.m, self.d, self.mat[0], None, f, self.g[a])
        mj.mj_jac(self.m, self.d, self.mat[1], None, f, self.g[b])
        return n @ (self.mat[1] - self.mat[0]) @ self.U * 1000.0

    def update(self, x):
        m = self.m
        d = self.d
        d.qpos[:] = state(x)
        mj.mj_fwdPosition(m, d)
        for j, n in enumerate([22, 28]):
            v = x[n + 3 : n + 6]
            L = d.xmat[self.bodies[j]].reshape(3, 3)
            self.U[n : n + 3, n : n + 3] = np.eye(3) * 0.001
            self.U[n + 3 : n + 6, n + 3 : n + 6] = L.T @ skew(v) / (v @ v)
        self.axes = d.xmat[self.bodies].reshape(2, 3, 3)[:, :, 2]
        self.tips = d.xpos[self.bodies] * 1e3 + self.axes * 102

    def measure(self, x):
        self.update(x)
        m = self.m
        d = self.d
        vec = np.zeros((7 + 26,))
        jac = np.zeros((len(vec), len(x)))
        for i, group in enumerate(self.groups):
            g = self.ids[self.k[i]]
            di = 0.10
            pix = None
            for b in group:
                dj = mj.mj_geomDistance(m, d, g, b, 0.11, self.ft)
                if dj < di:
                    di = dj
                    pix = self.ft.copy()
                    self.target_ids[i] = b
            if pix is None:
                raise ValueError("Candidate too far from finger surfaces")
            dir = (pix[3:] - pix[:3]) / di if abs(di) > 1.0e-10 else BASE_NORMALS[i]
            unit = normalize(dir) if dir @ dir > 0.001 else BASE_NORMALS[i]
            f = (pix[3:] + pix[:3]) * 0.5
            self.forces[i, :3] = f
            self.forces[i, 3:6] = unit
            self.forces[i, 6] = di
            vec[i] = di * 1000
            jac[i] = self.diff(g, self.target_ids[i], f, unit)
        # Barrier against penetration of all other surfaces.
        for c in d.contact:
            a, b = c.geom
            if (
                a in self.ids
                and b in self.target_ids
                and self.ids.index(a) == self.k[np.where(self.target_ids == b)[0][0]]
            ):
                continue
            if (
                b in self.ids
                and a in self.target_ids
                and self.ids.index(b) == self.k[np.where(self.target_ids == a)[0][0]]
            ):
                continue
            k = min(self.g[a], self.g[b]) + 7
            if c.dist * 1000 < vec[k]:
                vec[k] = c.dist * 1000
                jac[k] = self.diff(a, b, c.pos, c.frame[:3])
        return vec, jac

    def solve(
        self,
        init,
        prior=None,
        gap=43.0,
        dz=5.0,
        reg=1.0,
        target=None,
        ori=0.8,
        limit=140,
        prior_weight=1.0,
        reporting=False,
        plane=0.0,
        separation=36.0,
        ray=None,
    ):
        if prior is None:
            prior = init
        if target is None:
            target = np.array([0.46, 0.877, 0.115])
        target = normalize(target)
        if dz is not None:
            target = normalize(np.r_[normalize(target[:2]), dz / gap])
        a = np.maximum(self.lo + 0.001, np.minimum(init, self.hi - 0.001))
        identity = np.eye(len(a))
        scale = np.ones(33) * 5.0
        scale[:7] = 1.0
        smooth = np.zeros(33)
        smooth[:7] = 0.035
        cache = []

        def f(x, soft):
            measures, J = self.measure(x)
            y = (measures - smooth) * scale
            J = J * scale[:, None]
            cost = [(x - prior) / self.sigma * prior_weight * reg]
            grad = [identity / self.sigma[:, None] * prior_weight * reg]
            tangent = np.zeros((2, 3, len(x)))
            for j, h in enumerate((22, 28)):
                v = x[h + 3 : h + 6]
                cost.append(np.array([(np.linalg.norm(v) - 1) * 70]))
                grad.append((70 * normalize(v) @ identity[h + 3 : h + 6])[None])
                jrot = (
                    np.eye(3) - np.outer(normalize(v), normalize(v))
                ) / np.linalg.norm(v)
                tangent[j, :, h : h + 3] = np.eye(3)
                tangent[j, :, h + 3 : h + 6] = 102 * jrot
            gap_vec = self.tips[1] - self.tips[0]
            cost.append((gap_vec - target * gap) * ori)
            grad.append((tangent[1] - tangent[0]) * ori)
            cost.append((self.tips.mean(0) - [143, -46, 139]) * 0.045)
            grad.append(tangent.mean(0) * 0.045)
            if plane:
                # Center-to-center direction; parallel constraint is soft.
                cost.append((x[28:31] - x[22:25] - target * separation) * plane)
                grad.append((identity[28:31] - identity[22:25]) * plane)
                if ray is not None:
                    cost.append((self.axes.mean(0) - ray) * 9.0)
                    grad.append(
                        (tangent.mean(0) - 0.5 * (identity[22:25] + identity[28:31]))
                        * (9.0 / 102)
                    )
            # Keep the rear of the sticks from crossing.
            tail_vec = (x[28:31] - x[22:25]) * 2 - gap_vec
            h = normalize(tail_vec)
            length = np.linalg.norm(tail_vec)
            cost.append(np.array([max(0.0, 34.0 - length) * 0.21]))
            grad.append(
                (
                    -h
                    @ (
                        2 * (identity[28:31] - identity[22:25])
                        - tangent[1]
                        + tangent[0]
                    )
                    * float(length < 34.0)
                    * 0.21
                )[None]
            )
            cost.append(y * soft)
            grad.append(J * soft)
            if cache:
                cache.pop()
            cache.append(np.vstack(grad))
            return np.concatenate(cost)

        for q, n in [(0.65, limit // 3), (6.0, 2 * limit // 3)]:
            r = least_squares(
                lambda x, q=q: f(x, q),
                a,
                jac=lambda x: cache[0],
                x_scale=self.sigma,
                bounds=(self.lo, self.hi),
                max_nfev=n,
                ftol=1.0e-8,
            )
            a = r.x
        f(a, 6.0)
        if reporting:
            self.print(a)
        return a, r.cost

    def print(self, x):
        y, _ = self.measure(x)
        h = self.forces
        print(
            "q",
            x.round(4),
            "tips",
            self.tips.round(2),
            "dist",
            np.linalg.norm(np.diff(self.tips, axis=0)).round(1),
            "ncon",
            self.d.ncon,
            "angles",
            self.axes.round(3),
        )
        print(
            "g", self.target_ids, "mm", y[:7].round(3), "others", y[7:].min().round(4)
        )
        print("points\n", np.c_[h[:, :3] * 1000, h[:, 3:6]].round(2))
        print(
            "soft",
            max(
                (x[:22] - bounds(self.m, x)[1]).max(),
                (bounds(self.m, x)[0] - x[:22]).max(),
            ),
        )


def frame(u, v):
    w = normalize(np.cross(u, v))
    return np.c_[np.cross(w, u), w, u]


def axisup(s, slope=0.035):
    # A common vertical so that the tips end at the same height.
    gap = normalize(np.diff(s.tips, axis=0)[0])
    ref = -normalize(np.mean(s.axes, axis=0))
    v = normalize(np.cross(gap, ref))
    a = normalize(np.cross(v, gap))
    return a * np.cos(slope) + v * np.sin(slope)


def contact_basis(n, friction=0.68):
    c = np.arange(10) * 2 * np.pi / 10
    M = frame(n, [0, 0, 1])
    return M @ np.stack([friction * np.cos(c), friction * np.sin(c), np.ones(len(c))])


def solve_forces(
    s, j, up, grasp=0.0, squeeze=1.0, mu=0.63, override=None, desired=None
):
    h = s.forces[:3] if j == 0 else s.forces[3:]
    n = len(h)
    pos = s.d.xpos[s.bodies[j]]
    gap = normalize(s.tips[1] - s.tips[0])
    assert abs(up @ gap) < 0.8
    fg = -MASS * G * up
    other = grasp * (1 if j else -1) * gap
    if grasp:
        other -= 0.5 * WEIGHT * G * up
    if override is not None:
        other = override
    ext = np.r_[fg + other, np.cross(0.097 * s.axes[j], other) / 0.045]
    # F_i = sum of positive combinations inside the static friction cone.
    normal = h[:, 3:6]
    B = np.stack([contact_basis(q, mu) for q in normal])
    w = B.shape[2]
    W = np.concatenate(
        [
            np.vstack((np.eye(3), skew(a - pos) / 0.045)) @ b
            for a, b in zip(h[:, :3], B)
        ],
        axis=1,
    )
    I = np.eye(n * w)
    N = np.repeat(np.eye(n), w, axis=1)
    if desired is None:
        want = (
            np.array([0.38, 1.84, 1.51])
            if j == 0
            else np.array([0.56, 1.18, 0.94, 1.55])
        ) * squeeze
    else:
        want = np.array(desired) * squeeze
    A = np.vstack([W * 95.0, N, I * 0.54])
    y = np.r_[ext * 95, want, np.zeros(n * w)]
    try:
        coef, _ = nnls(A, y, maxiter=25 * n * w)
    except RuntimeError:
        coef = np.linalg.lstsq(A, y, rcond=None)[0].clip(0)
    press = N @ coef
    f = (B @ coef.reshape(n, w, 1)).reshape(n, 3)
    err = W @ coef - ext
    tang = np.linalg.norm(f - press[:, None] * normal, axis=1) / np.maximum(press, 1e-8)
    return {"force": f, "load": press, "tan": tang, "residual": err, "desired": want}


def preload(
    s, x, up=None, squeeze=(1.0, 1.0), grasp=0.0, mu=0.63, verbose=False, known=False
):
    if not known:
        s.measure(x)
    if up is None:
        up = axisup(s)
    m = s.m
    d = s.d
    m.opt.gravity[:] = -G * up
    mj.mj_forward(m, d)
    ctrl = x[:22].copy()
    effort = d.qfrc_bias[:22].copy()
    force = []
    load = []
    error = []
    ratio = []
    desired = []
    for j in [0, 1]:
        r = solve_forces(s, j, up, grasp, squeeze[j], mu)
        force.extend(r["force"])
        load.extend(r["load"])
        error.extend(r["residual"])
        ratio.extend(r["tan"])
        desired.extend(r["desired"])
    force = np.array(force)
    load = np.array(load)
    for i, (f, k) in enumerate(zip(force, s.target_ids)):
        mj.mj_jac(m, d, s.mat[0], None, s.forces[i, :3], s.g[k])
        effort -= f @ s.mat[0][:, :22]
    ctrl += effort / m.actuator_gainprm[:, 0]
    lo, hi = bounds(m, x)
    clip = np.maximum(ctrl - hi, lo - ctrl)
    ctrl = np.clip(ctrl, lo, hi)
    if verbose:
        print(
            "up",
            up.round(3),
            "N",
            load.round(3),
            "t",
            np.round(ratio, 2),
            "err",
            np.round(error, 5),
            "peak",
            max(abs(effort)).round(3),
            "limit",
            clip.max().round(4),
            "diff",
            (ctrl - x[:22]).round(3),
        )
    return ctrl, {
        "normal": load,
        "force": force,
        "ratio": np.array(ratio),
        "err": np.reshape(error, (2, 6)),
        "limit": clip,
        "effort": effort,
        "desired": np.array(desired),
        "up": up,
    }


def target(s, x, up, p, q, friction=0.75, mu=0.68):
    u, f = preload(s, x, up=up, squeeze=(p, q), mu=mu)
    m = s.m
    force = f["effort"] - s.d.qfrc_bias[:22]
    comp = (
        friction
        * np.tanh(force / np.maximum(0.004, m.dof_frictionloss[:22]) / 0.44)
        * m.dof_frictionloss[:22]
    )
    lo, hi = bounds(m, x)
    drive = np.clip(u + comp / m.actuator_gainprm[:, 0], lo, hi)
    return drive, f


def close_ik(
    s,
    x,
    up,
    depth=18.0,
    feed=0.0,
    support=0.85,
    slide=0.0,
    roll=None,
    lev=0.31,
    contrast=1.0,
    want=None,
):
    s.measure(x)
    # differential no-slip at the 7 finger contacts, solve simultaneously
    # for digit motion, upper shaft center translation and angular motion
    dof = 17
    a = np.eye(dof + 6)
    P = a[dof : dof + 3]
    W = a[dof + 3 :]
    I = a[:dof]
    u = normalize(s.tips[1] - s.tips[0])
    v = s.axes[1]
    forward = np.cross(up, u)
    delta = -depth * u + slide * forward
    if want is not None:
        delta = want
    have = np.array(
        [
            0.025,
            0.018,
            0.038,
            0.035,
            0.123,
            0.052,
            0.097,
            0.125,
            0.13,
            0.055,
            0.097,
            0.102,
            0.14,
            0.012,
            0.012,
            0.02,
            0.023,
        ]
    )
    rows = [lev * I / have[:, None], P / 9.0, W * 5.0]
    out = [np.zeros(dof + 6)]
    if roll is not None:
        rows.append((v @ W * 25)[None])
        out.append(np.array([roll * 25]))
    for i, k in enumerate(s.target_ids):
        contact = s.forces[i, :3]
        mj.mj_jac(s.m, s.d, s.mat[0], None, contact, s.g[k])
        J = s.mat[0, :, :dof] @ I * 1000
        F = J if i < 3 else J - P + skew((contact - s.d.xpos[s.bodies[1]]) * 1000) @ W
        normal = s.forces[i, 3:6]
        if i == 3:
            F = F * support
        if i <= 2:
            F *= 2.0
        weight = np.eye(3) + np.outer(normal, normal) * contrast * 2.0
        rows.append(weight @ F)
        out.append(np.zeros(3))
    # Finger travel minimizes the effort implied by contact kinematics,
    # while a soft endpoint constraint avoids trapping or crossing sticks.
    rows.append(1.6 * (P - skew(v * 98) @ W))
    out.append(delta * 1.6)
    M = np.vstack(rows)
    b = np.concatenate(out)
    dy = np.linalg.lstsq(M, b, rcond=None)[0]
    dx = dy[:dof]
    friction = s.m.dof_frictionloss[:dof] / s.m.actuator_gainprm[:dof, 0]
    off = dx + feed * friction * np.tanh(dx / 0.012)
    return np.r_[off, np.zeros(5)], {
        "dx": dx,
        "center": P @ dy,
        "omega": W @ dy,
        "error": np.linalg.norm(M @ dy - b),
    }


def clean(s, x, pad=0.000006):
    y = x.copy()
    for _ in range(6):
        s.measure(y)
        if not s.d.ncon:
            break
        J = []
        v = []
        for c in s.d.contact:
            k = s.diff(c.geom1, c.geom2, c.pos, c.frame[:3])
            J.append(k)
            v.append((-c.dist + pad) * 1000.0)
        jac = np.array(J)
        w = np.minimum(1.0, s.sigma * 6)
        w[22:] = 0.0
        dy = (
            w
            * np.linalg.lstsq(
                np.vstack([jac * w, np.eye(len(w)) * 0.13]),
                np.r_[v, np.zeros(len(w))],
                rcond=1e-4,
            )[0]
        )
        y += dy
    return y


def derive(fit, x, verbose=False, *, tilt=0.37, alignment=None):
    fit.measure(x)
    up = axisup(fit, tilt)
    u, force = target(fit, x, up, 1.0, 1.0, 0.8)
    length = np.linalg.norm(np.diff(fit.tips, axis=0))
    du, ik = close_ik(fit, x, up, depth=(length - 26.0) * 1.13, feed=0.87, lev=0.64)
    low, high = bounds(fit.m, x, 0.045)
    a = normalize(np.diff(fit.tips, axis=0)[0])
    local = np.array([np.cross(a, up), a, up])
    tip = (fit.tips - 4 * fit.axes) @ local.T
    yaw = -np.arctan2(local[1, 2], local[0, 2]) + 0.065
    Z = Rotation.from_euler("Z", yaw).as_matrix()
    if alignment is not None:
        Z = alignment
    if verbose:
        print("Ideal hand normals (N)", force["normal"].round(4))
        print(
            "Equilibrium residual (N and equivalent N at 45 mm)", force["err"].round(6)
        )
        print("Upper shaft rotation increment (rad)", ik["omega"].round(4))
    return {
        "x": x,
        "q": state(x),
        "u": u,
        "du": du,
        "R": Z @ local,
        "Z": Z,
        "lo": low,
        "hi": high,
        "tip": tip,
    }


def regenerate(s):
    """Reproduce both geometry solves of the selected multistart candidate.

    First search 267 of 1125 (zero based), then 1791 of 2250. The selected
    geometry is regenerated without depending on the rest of the search pool.
    """
    x = np.array(
        [
            1.38,
            -0.075,
            0.535,
            0.025,
            0.50,
            0.69,
            -0.08,
            1.01,
            0.84,
            0.54,
            0.015,
            1.16,
            0.65,
            0.6,
            0.02,
            1.4,
            0.66,
            0.046,
            0.73,
            0.05,
            1.28,
            0.71,
            66.0,
            1.0,
            94.0,
            0.70,
            -0.62,
            0.447,
            67.0,
            20.0,
            119.0,
            0.836,
            -0.49,
            0.222,
        ]
    )
    prior = x.copy()
    r = np.random.default_rng(7080 + 267)
    x += r.normal(0.0, r.uniform(0.22, 0.84), size=len(x)) * s.sigma
    x[0] = r.uniform(1.19, 1.69)
    x[2] = r.uniform(0.23, 0.9)
    x[4] = r.uniform(0.18, 1.025)
    x[17:22] = prior[17:22] + r.normal(0, 0.027, 5)
    x[22:25] += r.normal(0, 3, 3)
    x[28:31] += r.normal(0, 3, 3)
    mid = r.uniform(0.3, 0.68)
    dz = r.uniform(-10, 16)
    gap = r.uniform(40.0, 50.0)
    target = np.array([mid, np.sqrt(1.0 - mid * mid), 0.0])
    x, _ = s.solve(
        x,
        prior=prior * 0.47 + x * 0.53,
        target=target,
        dz=dz,
        gap=gap,
        ori=0.62,
        limit=113,
    )

    r = np.random.default_rng(347033 + 1791)
    assert r.integers(573) == 125  # seed 267 in the feasible subset
    prior = x.copy()
    x += r.normal(0.0, r.uniform(0.06, 0.53), size=len(x)) * s.sigma
    x[17:22] = prior[17:22] + r.normal(0, 0.022, 5)
    # Natural opening plane, angle of convergence, lift direction
    ray = normalize(
        np.array(
            [r.uniform(0.54, 0.92), r.uniform(-0.81, -0.42), r.uniform(0.22, 0.52)]
        )
    )
    t0 = np.array(
        [r.uniform(-0.18, 0.33), r.uniform(0.47, 0.87), r.uniform(0.38, 1.21)]
    )
    target = normalize(t0 - ray * (ray @ t0))
    gap = r.uniform(39.5, 56.0)
    separation = r.uniform(30, 43)
    plane = r.uniform(0.32, 1.3)
    x[25:28] = normalize(ray - target * 0.5 * (gap - separation) * 0.01)
    x[31:34] = normalize(ray + target * 0.5 * (gap - separation) * 0.01)
    mid = (x[22:25] + x[28:31]) / 2
    x[22:25] = mid - target * separation / 2
    x[28:31] = mid + target * separation / 2
    x, _ = s.solve(
        x,
        prior=prior * 0.32 + x * 0.68,
        target=target,
        dz=None,
        gap=gap,
        ori=0.75,
        limit=126,
        plane=plane,
        separation=separation,
        ray=ray,
    )

    return clean(s, x)


def towards_tail(fit, original, advance_mm=24.0, tilt=0.75):
    """Slide both cylindrical shafts along their axes and re-solve statics.

    The arm origin changes to keep the lower tip over the same workspace.
    Keep the original table, gravity, rod dimensions and all contact surfaces.
    """
    x = original["x"].copy()
    fit.measure(x)
    for j, start in enumerate((22, 28)):
        x[start : start + 3] += advance_mm * fit.axes[j]
    grasp = derive(fit, x, tilt=tilt, alignment=original["Z"])
    if fit.d.ncon or np.max(np.abs(fit.forces[:, 6])) > 0.0001:
        raise ValueError(
            "The new shaft position cannot preserve the seven support regions"
        )
    return dict(
        **grasp,
        work_tip=original["tip"][0],
        advance_mm=advance_mm,
        tilt=tilt,
        approach=np.array([0.0, -0.065, 0.024]),
    )


def check(write_tail=False):
    with np.load(GRIP) as design:
        s = Fit()
        seed = regenerate(s)
        np.testing.assert_allclose(seed, design["x"], rtol=1.0e-8, atol=1.0e-8)
        re = derive(s, design["x"], True)
        assert s.d.ncon == 0
        assert np.max(s.forces[:, 6]) < 0.0001
        for k in re:
            np.testing.assert_allclose(re[k], design[k], rtol=1.0e-10, atol=1.0e-10)
        variant = towards_tail(s, design)
        if write_tail:
            np.savez_compressed(TAIL_GRIP, **variant)
        with np.load(TAIL_GRIP) as z:
            for k, v in variant.items():
                np.testing.assert_allclose(v, z[k], rtol=1.0e-10, atol=1.0e-10)
    print("Solved hand preload and motion from seven contacts.")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--write-tail",
        action="store_true",
        help="Regenerate the grip closer to the tail",
    )
    check(p.parse_args().write_tail)
