"""Parametric Wave 01 glove layout in millimetres.

All parts are solids generated from the same parametric section used by the
fit checker, drawings and neutral STEP assembly. The vendor meshes are read
only as a datum. The mounting surfaces and soft goods require physical fit-up.
"""

from dataclasses import dataclass
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import shapely as sh
import trimesh as tm
from glove_elastic import FE, MIDDLE_LEAF, PP_LENGTH, ROOT_LEAF, SPIRAL
from glove_elastic import SCALE, DEPTH
from glove_spiral import disk, outline
from hand import wave_xml
from shapely.geometry import LineString, Polygon, box

# Colours identify the two torque paths. Density in g/mm^3.
MATERIAL = {
    "rail": ("#486575", 0.00122),
    "carrier": ("#345061", 0.00122),
    "frame": ("#d8e0e4", 0.00122),
    "root": ("#eb9042", 0.0079),
    "middle": ("#e99a48", 0.0079),
    "rotor": ("#13bcad", 0.00765),
    "arm": ("#188b8e", 0.0027),
    "axle": ("#b7c9d2", 0.00765),
    "cover": ("#7acabf", 0.00118),
    "pad": ("#90a8b1", 0.00055),
    "band": ("#466372", 0.00075),
}
SOFT = {"band", "pad"}
RUBBER = {"root", "middle", "rotor"}
AXIS = {"h": [0, 1, 2], "s": [2, 0, 1], "y": [0, 2, 1]}
PIVOT_H = 22.78
LID_H = PIVOT_H + DEPTH + 0.10
SIDE = 0.78
IP_FLOOR = MIDDLE_LEAF.height - 1.15
IP_ROOF = MIDDLE_LEAF.plane(MIDDLE_LEAF.count - 1) + 1.08


def fixed(p=(0.0, 0.0, 0.0), R=None):
    a = np.eye(4)
    a[:3, 3] = p
    if R is not None:
        a[:3, :3] = R
    return a


def rz(t):
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry(t):
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def transform(v, G):
    return v @ G[:3, :3].T + G[:3, 3]


def rounded(a, b, c, d, r=0.45):
    if r == 0.0:
        return box(a, b, c, d)
    return box(a + r, b + r, c - r, d - r).buffer(r, quad_segs=5)


@lru_cache(maxsize=4)
def planar(s=SPIRAL):
    return outline(s)


@lru_cache(maxsize=320)
def extruded(p, start, end, axis):
    poly = sh.geometry.polygon.orient(p, sign=1.0)
    m = tm.creation.extrude_polygon(poly, end - start, engine="triangle")
    m.apply_translation([0.0, 0.0, start])
    m.vertices = m.vertices[:, AXIS[axis]]
    if axis == "y":
        m.invert()
    return m


@dataclass(frozen=True)
class Piece:
    name: str
    holder: str
    kind: str
    poly: Polygon
    lo: float
    hi: float
    axis: str = "h"

    def mesh(self):
        return extruded(self.poly, self.lo, self.hi, self.axis)

    @property
    def color(self):
        return MATERIAL[self.kind][0]

    @property
    def grams(self):
        return self.poly.area * (self.hi - self.lo) * MATERIAL[self.kind][1]


def main_guide(blade, stem, holder, zero, slide):
    """Straight cassette and comb separator drawn as a single section."""
    width = blade.width / 2.0 + 0.25
    outer = width + SIDE
    floor = blade.height - 1.15
    roof = blade.plane(blade.count - 1) + 1.08
    profile = rounded(-outer, floor, outer, roof, 0.36)
    gap = 0.12 if slide else 0.02
    for j in range(blade.count):
        z = blade.plane(j)
        hole = box(
            -width, z - (blade.gauge + gap) * 0.5, width, z + (blade.gauge + gap) * 0.5
        )
        profile = profile.difference(hole)
    s0, s1 = (-69.0, -blade.a) if stem == "mc" else (10.0, PP_LENGTH - blade.a)
    if not slide:
        s0, s1 = blade.a, blade.a + blade.grip + 0.08
    return Piece(
        stem + ("_pocket" if slide else "_capture"),
        holder,
        "rail" if slide else "carrier",
        profile,
        s0,
        s1,
        "s",
    )


def ribbons(blade, q, stem, holder, zero):
    for j in range(blade.count):
        line = blade.trace(q, j)
        line[:, 0] += zero
        poly = (
            LineString(line)
            .buffer(blade.gauge / 2.0, cap_style="flat", join_style="mitre")
            .simplify(1.0e-6)
        )
        yield Piece(
            f"{stem}_strip_{j + 1}",
            holder,
            "root" if stem == "mc" else "middle",
            poly,
            -blade.width / 2.0,
            blade.width / 2.0,
            "y",
        )


def spiral_plate(angle=0.0):
    # Deformed preview uses the two clamped-end rod solutions. Reference
    # geometry for manufacturing and the finite element check is outline().
    if abs(angle) < 1.0e-8:
        return planar()
    p = SPIRAL.solve(-angle, 96)["center"]
    return deflected(p, -angle)


def deflected(p, gamma):
    s = SPIRAL
    core = LineString(p).buffer(s.radial * 0.5, quad_segs=6, join_style="mitre")
    for i, side in [(0, -1), (-1, 1)]:
        v = p[i] / np.linalg.norm(p[i])
        a = p[i] + 0.63 * side * v
        core = core.union(LineString([p[i], a]).buffer(0.34, quad_segs=5))
    body = sh.union_all(
        [
            core,
            sh.affinity.rotate(core, 180, origin=(0, 0)),
            disk(s.hub, 24),
            disk(s.outside, 32)
            .intersection(box(-9, -7.84, 9, 7.84))
            .difference(disk(s.wall, 30)),
        ]
    )
    key = disk(1.52, 24).intersection(box(-1.30, -2.0, 1.30, 2.0))
    return body.difference(sh.affinity.rotate(key, gamma, use_radians=True))


def compact_head(flexion_support):
    """Coaxial cartridge tucked below MCP flexion strips.

    The stationary ring is fixed to the intermediate MCP link. The output
    rocker on the underside rotates with PP. All dimensions are millimetres.
    """
    # The lower portal leaves a swept cone for the output arm.
    yield Piece(
        "anchor", "fe", "arm", rounded(3.1, -4.9, 5.45, 4.9, 0.34), 10.84, 17.78
    )
    for side in (-1, 1):
        a, b = sorted([side * 3.25, side * 4.85])
        yield Piece(
            f"post_{side}",
            "fe",
            "arm",
            rounded(3.10, 17.78, 4.47, 22.12, 0.27),
            a,
            b,
            "y",
        )
    L = 8.98 * SCALE
    bore = disk(1.105)
    yield Piece("floor", "fe", "frame", disk(L).difference(bore), 22.12, PIVOT_H - 0.10)
    sleeve = disk(L).difference(
        smaller(disk(8.13).intersection(box(-9, -7.87, 9, 7.87)))
    )
    yield Piece("stator", "fe", "arm", sleeve, PIVOT_H - 0.10, LID_H)
    yield Piece("shield", "fe", "cover", disk(L).difference(bore), LID_H, LID_H + 0.49)
    key = smaller(disk(1.514).intersection(box(-1.294, -2, 1.294, 2)))
    yield Piece("spindle", "pp", "axle", key, 21.88, LID_H + 0.59)
    # Round bearing journals above and below the two flats on the drive.
    lower = disk(1.063).difference(key)
    # Make a single bearing with external journal rings plus a double-D core.
    yield Piece("bearing", "pp", "axle", lower, 21.88, PIVOT_H - 0.05)
    yield Piece("cap_bearing", "pp", "axle", lower, LID_H - 0.05, LID_H + 0.59)
    yield Piece("head", "pp", "axle", disk(1.53), LID_H + 0.59, LID_H + 0.96)
    lever = disk(1.58).union(rounded(0.0, -1.21, 18.75, 1.21, 0.82))
    yield Piece("rocker", "pp", "axle", lever, 20.38, 21.88)
    yield Piece(
        "rocker_web",
        "pp",
        "arm",
        rounded(14.6, -1.20, 18.75, 1.20, 0.66),
        IP_ROOF,
        20.38,
    )
    if flexion_support:
        # Only fingers fitted with a dorsal flexion strip need this bridge.
        yield Piece(
            "datum_mast",
            "fe",
            "arm",
            rounded(2.36, -3.12, 5.00, 3.12, 0.30),
            LID_H + 0.49,
            27.65,
        )
        yield Piece(
            "datum_lug",
            "fe",
            "arm",
            rounded(2.36, -3.12, 13.69, 3.12, 0.57),
            27.65,
            ROOT_LEAF.height - 1.15,
        )
    else:
        yield Piece(
            "seat",
            "pp",
            "carrier",
            rounded(-4.0, IP_FLOOR, 4.0, IP_ROOF, 0.36),
            12.8,
            22.8,
            "s",
        )


def hardware(flexion_support, side_support):
    if flexion_support:
        for blade, stem, zero, first, second in (
            (ROOT_LEAF, "mc", 0.0, "base", "fe"),
            (MIDDLE_LEAF, "ip", PP_LENGTH, "pp", "mp"),
        ):
            mc = stem == "mc"
            pocket = main_guide(blade, stem, first, zero, True)
            capture = main_guide(blade, stem, second, 0.0, False)
            yield pocket
            yield capture
            outer = blade.width / 2 + 0.25 + SIDE
            low = blade.height - 1.15
            high = blade.plane(blade.count - 1) + 1.08
            contour = rounded(-outer, low, outer, high, 0.36)
            yield Piece(
                stem + "_stop",
                first,
                "frame",
                contour,
                pocket.lo - (1.0 if mc else 0.5),
                pocket.lo,
                "s",
            )
            yield Piece(
                stem + "_stop_end",
                second,
                "frame",
                contour,
                capture.hi,
                capture.hi + 0.56,
                "s",
            )
    if side_support or flexion_support:
        yield from compact_head(flexion_support)


def smaller(p):
    return sh.affinity.scale(p, SCALE, SCALE, origin=(0.0, 0.0))


def robot(left=False):
    m = mj.MjModel.from_xml_string(ET.tostring(wave_xml(left=left), encoding="unicode"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d


def shape(m, d, k):
    a = m.geom_dataid[k]
    i = m.mesh_vertadr[a]
    j = m.mesh_faceadr[a]
    pts = (
        m.mesh_vert[i : i + m.mesh_vertnum[a]] @ d.geom_xmat[k].reshape(3, 3).T
        + d.geom_xpos[k]
    )
    faces = m.mesh_face[j : j + m.mesh_facenum[a]]
    return tm.Trimesh(pts * 1.0e3, faces, process=False)


class Datum:
    """Full vendor geometry at rest, all link transforms from the joint tree."""

    def __init__(self, left=False, *, vis=True, index="center"):
        if index not in ("free", "center", "full"):
            raise ValueError(index)
        self.index = index
        self.m, self.d = robot(left)
        self.left = left
        self.side = "left" if left else "right"
        self.sign = -1 if left else 1
        self.groups = {}
        self.parents = {}
        self.initial = []
        m, d = self.m, self.d
        for b in range(1, m.nbody):
            self.groups[b] = m.body(b).name.split("_", 1)[1]
        self.meshes = {}
        for k in range(m.ngeom):
            if m.geom_group[k] != (1 if vis else 3):
                continue
            b = int(m.geom_bodyid[k])
            self.meshes[k] = (b, shape(m, d, k))
        for i, j in enumerate(FE):
            z = d.xanchor[j] * 1000.0
            diff = d.xanchor[j + 2] * 1000.0 - z
            np.testing.assert_allclose(diff, [0.0, 0.0, 47.0], atol=0.005)
            # Right and left share the manufacturing coordinates. Use the
            # local y reflection also for the handed winding of the spiral.
            B = np.array([[0.0, 0.0, -1.0], [0.0, self.sign, 0.0], [1.0, 0.0, 0.0]])
            anchor = fixed(z, B)
            self.initial.append(anchor)
            self.parents[i] = {
                "base": m.body_parentid[m.jnt_bodyid[j]],
                "fe": m.jnt_bodyid[j],
                "pp": m.jnt_bodyid[j + 1],
                "mp": m.jnt_bodyid[j + 2],
            }
        self.inv = [
            np.linalg.inv(fixed(1000.0 * d.xpos[b], d.xmat[b].reshape(3, 3)))
            for b in range(m.nbody)
        ]
        self.pose(np.zeros(22))

    def pose(self, q):
        self.d.qpos[:] = q
        mj.mj_kinematics(self.m, self.d)
        self.move = [
            fixed(1000.0 * self.d.xpos[b], self.d.xmat[b].reshape(3, 3)) @ x
            for b, x in enumerate(self.inv)
        ]

    def frames(self, i):
        p = self.initial[i]
        result = {
            key: self.move[b] @ p @ fixed([PP_LENGTH if key == "mp" else 0.0, 0.0, 0.0])
            for key, b in self.parents[i].items()
        }

        return result

    def local_mesh(self, i, holder):
        anchor = self.initial[i] @ fixed(
            [PP_LENGTH if holder == "mp" else 0.0, 0.0, 0.0]
        )
        meshes = [a for b, a in self.meshes.values() if b == self.parents[i][holder]]
        return tm.util.concatenate(meshes).apply_transform(np.linalg.inv(anchor))

    @lru_cache(maxsize=32)
    def mount(self, i):
        if not i and self.index == "free":
            return ()
        full = bool(i or self.index == "full")
        parts = []

        def shoe(name, holder, start, end, width, top, edge):
            body = self.local_mesh(i, holder)
            slices = [
                tm.intersections.mesh_plane(
                    body, [1.0, 0.0, 0.0], [s, 0.0, 0.0]
                ).reshape(-1, 3)
                for s in [start, end]
            ]
            v = body.vertices
            profile = np.vstack(slices + [v[(v[:, 0] > start) & (v[:, 0] < end)]])[
                :, 1:
            ]
            outline = sh.MultiPoint(profile).convex_hull.simplify(0.008)
            # Nominal interface for a cast-in-place liner. A compliant,
            # noncontact-side cuff retains the pad. No rigid side leaves.
            bore = outline.buffer(0.03, quad_segs=6)
            shell = bore.buffer(0.24, quad_segs=6)
            body = box(-width, edge, width, top).difference(shell)
            cuff = shell.difference(bore).intersection(box(-6.48, edge, 6.48, top))
            for tag, kind, poly in (("shoe", "pad", body), ("sling", "band", cuff)):
                if not poly.is_valid or poly.geom_type != "Polygon" or poly.is_empty:
                    raise ValueError((i, holder, tag, poly.geom_type))
                parts.append(
                    Piece(name + "_" + tag, holder, kind, poly, start, end, "s")
                )

        shoe("knuckle", "fe", 3.13, 5.39, 4.74, 10.84, 7.75)
        shoe("proximal", "pp", 13.5, 22.0, 3.55, IP_FLOOR, 5.80)
        if full:
            shoe("distal", "pp", 30.5, 39.0, 3.76, IP_FLOOR, 5.8)
            shoe("middle", "mp", 6.85, 14.15, 3.75, MIDDLE_LEAF.height - 1.15, 5.8)
            # Each metacarpal shoe is free of its neighbour. In particular
            # the fifth follows its own metacarpal through palm cupping.
            body = self.local_mesh(i, "base")
            for label, start, end in (
                ("proximal", -51.0, -40.0),
                ("distal", -29.0, -17.0),
            ):
                mid = np.arange(start, end + 0.1, 0.25)
                q = np.linspace(-3.74, 3.74, 17)
                orig = np.stack(
                    np.broadcast_arrays(mid[:, None], q[None, :], 85.0), -1
                ).reshape(-1, 3)
                hit, idx, _ = body.ray.intersects_location(
                    orig,
                    np.broadcast_to([0.0, 0.0, -1.0], orig.shape),
                    multiple_hits=False,
                )
                h = np.full(len(orig), -np.inf)
                h[idx] = hit[:, 2]
                trim = h.reshape(len(mid), -1).max(1) + 0.17
                if not np.isfinite(trim).all():
                    raise RuntimeError("Metacarpal interface outside reference")
                poly = Polygon(
                    [
                        *zip(mid, trim),
                        (end, ROOT_LEAF.height - 1.15),
                        (start, ROOT_LEAF.height - 1.15),
                    ]
                ).simplify(0.035)
                parts.append(
                    Piece("palm_" + label, "base", "pad", poly, -3.74, 3.74, "y")
                )
        return tuple(parts)

    def module(self, i, *, flex=True, soft=True, rotor=True):
        enabled = i != 0 or self.index == "full"
        side = i != 0 or self.index != "free"
        if not side:
            return
        yield from hardware(enabled, side)
        if soft:
            yield from self.mount(i)
        if flex:
            j = FE[i]
            if enabled:
                yield from ribbons(ROOT_LEAF, self.d.qpos[j], "mc", "base", 0.0)
                yield from ribbons(
                    MIDDLE_LEAF, self.d.qpos[j + 2], "ip", "pp", PP_LENGTH
                )
            if not rotor:
                return
            yield Piece(
                "spiral",
                "fe",
                "rotor",
                smaller(spiral_plate(self.d.qpos[j + 1])),
                PIVOT_H,
                PIVOT_H + DEPTH,
            )


def flexion(root=0.0, aa=0.0, pip=0.0, dip=0.0, *, palm=0.0):
    q = np.zeros(22)
    q[17] = np.deg2rad(palm)
    for i, x in enumerate((root, aa, pip, dip)):
        q[FE + i] = np.deg2rad(x)
    return q
