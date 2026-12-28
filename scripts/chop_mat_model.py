"""Pinch two round rods on a compressible table runner with four fingertips.

Vertical prismatic cells with elastic coupling give a local indentation under
each finger. There are no actuators on the runner. Stiffness and mass scale
with each cell's surface area. This is a compliant foundation approximation,
without cloth wrinkles or tangential deformations.
"""

import itertools
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from chop_design import bounds
from chop_model import rod
from chop_pickup_grip import PalmPads, yaw
from chop_pickup_plan import Bench, Solver, path, quat, scene
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
from t800_model import text
from t800_plan import smooth


def surface(
    b,
    visual=False,
    k=28.0,
    mass=0.00065,
    mu=0.45,
    depth=0.010,
    pitch=8,
    span=4,
    damping=0.68,
    link=0.08,
    halfwidth=42.0,
    center=0.114,
    layer=True,
    nails=None,
    nail_digits=None,
):
    xml = scene(b.edge, b.B, b.food, visual, facets=b.facets, as_xml=True)
    if nails is not None:
        from nails import DIGITS, attach

        attach(xml, nails, digits=DIGITS if nail_digits is None else nail_digits)
    world = xml.find("worldbody")
    board = world.find("geom[@name='table']")
    board.set("contype", "0")
    board.set("conaffinity", "1")

    # inner patch between two rigid work areas
    def block(name, x0, x1, y0, y1, z):
        g = (
            board
            if name == "table"
            else ET.SubElement(world, "geom", **dict(board.attrib))
        )
        g.set(
            "pos", text(b.edge + b.B @ [(x0 + x1) / 2, (y0 + y1) / 2, -0.018 - z / 2])
        )
        g.set("size", text([(x1 - x0) / 2, (y1 - y0) / 2, 0.018 - z / 2]))
        g.set("name", name)

    w = halfwidth * 0.001
    if not layer:
        board.set("friction", text([mu, 0.0006, 0.0002]))
        board.set("solref", ".002 1")
        board.set("solimp", ".91 .98 .0007")
        return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    block("table", 0.0, 0.390, -0.288, -w, 0.0)
    block("table2", 0.0, 0.390, w, 0.364, 0.0)
    block("base", 0.0, 0.390, -w, w, depth)
    X = np.r_[0.0, center + 0.001 * pitch * np.arange(-span, span + 1), 0.390]
    Y = np.linspace(-w, w, round(2 * halfwidth / pitch) + 1)
    b.grid = (X, Y)
    tend = xml.find("tendon")
    if tend is None:
        tend = ET.SubElement(xml, "tendon")
    for i, (a, c) in enumerate(itertools.pairwise(X)):
        for j, (d, e) in enumerate(itertools.pairwise(Y)):
            name = f"pad_{i}_{j}"
            rel = (c - a) * (e - d) / (0.008 * 0.008)
            # passive normal springs preloaded only by the tile's own weight
            body = ET.SubElement(
                world,
                "body",
                name=name,
                pos=text(b.edge + b.B @ [(a + c) / 2, (d + e) / 2, -depth / 2]),
                quat=text(quat(b.B)),
            )
            ET.SubElement(
                body,
                "joint",
                name=name,
                type="slide",
                axis="0 0 1",
                stiffness=str(k * rel),
                damping=str(2 * damping * np.sqrt(k * mass) * rel),
                springref=str(mass * 9.81 / k),
                limited="true",
                range=text([-depth + 0.0008, 0.00015]),
                solreflimit=".002 1",
            )
            ET.SubElement(
                body,
                "geom",
                name=name,
                type="box",
                size=text(
                    [(c - a) / 2 - 0.000012, (e - d) / 2 - 0.000012, depth * 0.5]
                ),
                mass=str(mass * rel),
                contype="2",
                conaffinity="1",
                condim="6",
                priority="2",
                friction=text([mu, 0.0006, 0.0002]),
                solref=".002 1",
                solimp=".91 .98 .0007",
                rgba=".2 .31 .36 1",
            )
            if link:
                for u, v in [(i - 1, j), (i, j - 1)]:
                    if u < 0 or v < 0:
                        continue
                    elem = ET.SubElement(tend, "fixed", stiffness=str(k * link))
                    ET.SubElement(elem, "joint", joint=name, coef="1")
                    ET.SubElement(elem, "joint", joint=f"pad_{u}_{v}", coef="-1")
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class PaddedBench(Bench):
    def __init__(self, *, layer=True, **opts):
        super().__init__(facets=None)
        self.options = {"layer": layer, **opts}
        self.m = surface(self, **self.options)
        self.ik = Solver(self.m)
        self.ik.hi[1] = 0.337

    def visual(self):
        return surface(self, True, **self.options)

    @classmethod
    def replay(cls, z):
        """Restore the support mesh recorded in an archive, including its cell order."""
        x, y = z["grid_x"], z["grid_y"]
        span = (len(x) - 3) // 2
        b = cls(
            center=x[span + 1],
            halfwidth=round(1000 * y[-1], 8),
            pitch=round(1000 * (x[2] - x[1]), 8),
            span=span,
            nails=float(z["nails_mm"]) if "nails_mm" in z else None,
            nail_digits=z["nail_digits"].tolist() if "nail_digits" in z else None,
        )
        for a, ref in zip(b.grid, (x, y), strict=True):
            np.testing.assert_allclose(a, ref, rtol=0.0, atol=1e-10)
        return b


FINGERS = [(57, 58), (75, 76), (93, 94), (116, 117)]


def pose(az, down, roll=0.0):
    return yaw(az) @ Rot.from_euler("yx", [np.pi / 2 + down, roll]).as_matrix()


def q0(flex=0.4, base=0.46):
    return np.r_[
        0.41,
        -0.04,
        0.34,
        0.01,
        0.19,
        flex,
        0.015,
        base,
        0.29,
        flex,
        -0.025,
        base,
        0.27,
        flex,
        0.008,
        base,
        0.23,
        0.06,
        flex,
        0.04,
        base,
        0.32,
    ]


# opposite sides of each shaft, from index to pinky
Y = np.r_[21.0, 21.0, -21.0, -21.0]
SIDE = np.r_[1.0, -1.0, 1.0, -1.0]
ACTIVE = np.r_[5:22]


def contact_along_axis(pts):
    # nearest in projection normal to rod axis
    ids = ConvexHull(pts[:, 1:]).vertices
    a = pts[ids]
    b = np.roll(a, -1, axis=0)
    v = b - a
    t = -np.einsum("ij,ij->i", a[:, 1:], v[:, 1:]) / np.sum(v[:, 1:] ** 2, axis=1)
    p = a + np.clip(t, 0.0, 1.0)[:, None] * v
    dist = np.linalg.norm(p[:, 1:], axis=1)
    k = dist.argmin()
    return np.r_[dist[k] - 4.0, p[k]]


class PinchFit(PalmPads):
    def contact(self, q, R, O):
        self.d.qpos[:22] = q
        mj.mj_fwdPosition(self.m, self.d)
        out = []
        centers = []
        for i, (a, b) in enumerate(FINGERS):
            pts = []
            table = []
            for j in (a, b):
                v = self.geoms[j]
                u = (
                    v @ self.d.geom_xmat[j].reshape(3, 3).T + self.d.geom_xpos[j]
                ) @ R.T * 1e3 - O
                u[:, 1] -= Y[i]
                pts.append(contact_along_axis(u))
                table.append(u)
            c = pts[int(pts[1][0] < pts[0][0])]
            allv = np.vstack(table)
            center = (allv.min(0) + allv.max(0)) * 0.5
            centers.append(center)
            out.append(np.r_[c, allv[:, 2].min()])
        col = np.zeros(4)
        for c in self.d.contact:
            if max(c.geom) < 118:
                i = np.searchsorted([57, 75, 93], max(c.geom))
                col[i] = min(col[i], c.dist * 1000)
        return np.array(out), np.array(centers), col

    def matrix(self, q, R, O):
        # Exact closest-contact result using the MuJoCo capsules.
        m, d = self.m, self.d
        d.qpos[:22] = q
        for j in range(2):
            c = O + [0.0, 42 * (j - 0.5), 0.0]
            d.qpos[22 + j * 7 : 29 + j * 7] = rod(R.T @ c * 0.001, R[0])
        mj.mj_fwdPosition(m, d)
        ft = np.zeros(6)
        out = []
        for i, g in enumerate(FINGERS):
            row = []
            for k in g:
                di = mj.mj_geomDistance(m, d, self.fit.ids[int(i < 2)], k, 0.05, ft)
                pt = R @ ft[3:] * 1000 - O
                pt[1] -= Y[i]
                n = R @ (ft[3:] - ft[:3]) / di
                row.append(np.r_[di * 1000, pt, n])
            out.append(min(row, key=lambda v: v[0]))
        return np.array(out)


def optimize(
    az=38.0, down=0.15, roll=0.0, f=0.52, bt=0.6, sink=3.6, dist=0.14, X=(0.0, 0.0)
):
    c = PinchFit()
    R = pose(az, down, roll)
    ref = q0(f, bt)
    ref[0:5] = [0.2, 0.05, 0.1, 0.03, 0.12]
    pts = c.pose(ref, R)
    O0 = pts[1:].mean(0) - [4.0, 0.0, -4.0 - sink]
    active = ACTIVE
    low, high = bounds(c.m, ref, 0.18)
    dv = np.r_[0.24, 0.12, 0.38, 0.38] * 0.9
    scale = np.r_[np.tile(dv, 3), 0.13, dv, [16, 16, 10]]
    start = np.r_[ref[active], O0]
    lo = np.r_[low[active] + 0.012, O0 - 30]
    hi = np.r_[high[active] - 0.012, O0 + 30]
    Q = ref.copy()
    x0 = np.repeat(X, 2)

    def calc(y, w):
        Q[active] = y[:-3]
        k, center, col = c.contact(Q, R, y[-3:])
        pt = k[:, 1]
        # avoid unstable deep overlap by keeping desired fingertip on the correct side
        D = (k[:, 0] - dist) * w
        sinks = k[:, 4] + 4.0 + sink
        return np.r_[
            (y - start) / scale,
            np.minimum(center[:, 1] * SIDE - 9.0, 0.0) * 4,
            D,
            (k[:, 2] * SIDE - (4.0 + dist)) * 0.3,
            sinks * 1.35,
            (k[:, 3] - 0.4) * 1.1,
            center[:, 0] * 0.025,
            (center[:, 0] - x0) * 0.05,
            np.diff(center[:, 0].reshape(2, 2), axis=1).ravel() * 0.1,
            (pt - x0) * 0.18,
            np.diff(pt.reshape(2, 2), axis=1).ravel() * 0.55,
            col * 8,
        ]

    y = start.clip(lo, hi)
    for w in [0.55, 2.0, 14.0]:
        res = least_squares(
            lambda z, w=w: calc(z, w),
            y,
            bounds=(lo, hi),
            x_scale=scale,
            max_nfev=45,
            ftol=5e-6,
        )
        y = res.x
    Q[active] = y[:-3]
    return c, Q, R, y[-3:]


def pinch(
    b,
    design=None,
    grip=0.95,
    open_mm=1.65,
    lower=1.0,
    h=29.0,
    pull=103.0,
    align=(0.0, 0.0, 1.0),
    shift=0.0,
    lateral=0.0,
):
    """Continuous descent, temporary grip around the two centers, lift and release at the rim."""
    c, q, R, O = optimize() if design is None else design
    tend = 3540
    m, d = c.m, c.d
    pts = c.matrix(q, R, O)
    m.opt.gravity[:] = -9.81 * R[2]
    mj.mj_forward(m, d)
    u = q + d.qfrc_bias[:22] / m.actuator_gainprm[:, 0]
    J = np.zeros((3, m.nv))
    A = []
    G = []
    for i, g in enumerate(FINGERS):
        point = R.T @ (pts[i, 1:4] + [0.0, Y[i], 0.0] + O) * 0.001
        mj.mj_jac(m, d, J, None, point, m.geom_bodyid[g[1]])
        A.append(R @ J[:, :22] * 1000)
        G.append(-(SIDE[i] * R[1] @ J[:, :22]) / m.actuator_gainprm[:, 0])
    G = np.array(G)
    A = np.vstack(A)
    weight = np.sqrt(6.0 / m.actuator_gainprm[:, 0])
    # lateral clearance before descent
    delta = (
        weight
        * np.linalg.lstsq(
            np.vstack([A * weight, 9.0 * np.eye(22)]),
            np.r_[
                np.c_[np.zeros(4), SIDE * open_mm, np.zeros(4)].ravel(), np.zeros(22)
            ],
            rcond=None,
        )[0]
    )
    # joint targets from free-space stiffness and release/closure contact loads
    clock = np.arange(0, tend + 1, 20)
    pos = np.zeros((len(clock), 3))
    pos[:, 0] += 104.0 + shift
    pos[:, 1] = lateral
    pos[:, 2] = (
        43.0
        - (43.0 + lower) * smooth((clock - 90.0) / 410.0)
        + (lower + h) * smooth((clock - 910.0) / 480.0)
    )
    if pull:
        pos[:, 0] -= pull * smooth((clock - 1300.0) / 720.0)
        pos[:, 2] -= (h + lower) * smooth((clock - 1990.0) / 515.0) - (
            lower + 49.0
        ) * smooth((clock - 2970.0) / 420.0)
        pos += smooth((clock - 1320.0) / 715.0)[:, None] * align
    rot = np.broadcast_to(b.B @ R, (len(clock), 3, 3))
    plan = path(b.ik, clock, b.c0 + (pos - O) @ b.B.T * 0.001, rot, b.look)
    t = np.arange(0, tend, 2)
    uopen = 1.0 - smooth((t - 500.0) / 227.0)
    ug = smooth((t - 611.0) / 210.0)
    if pull:
        uopen += smooth((t - 2630.0) / 280.0)
        ug -= smooth((t - 2530.0) / 204.0)
    cmd = (
        u
        + uopen[:, None] * delta
        + ug[:, None] * np.sum(np.asarray(grip).reshape(-1, 1) * G, 0)
    )

    return plan, cmd.repeat(4, 0), q + delta
