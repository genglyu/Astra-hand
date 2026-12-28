"""Stage props in MuJoCo. Each prop has its own free joint and only passive contact."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import ROOT, wave_xml
from scipy.spatial.transform import Rotation

OUT = ROOT / "outputs/v3/tricks"
CACHE = ROOT / ".cache/tricks"
RADIUS = 0.0158
HALF = 0.00145
FE = np.array([5, 9, 13, 18])
SPLAY = FE + 1
PIP = FE + 2
DIP = FE + 3
KNUCKLE = 0.30
LENGTH = np.array([np.sin(KNUCKLE), 0.0, np.cos(KNUCKLE)])
UP = np.array([-np.cos(KNUCKLE), 0.0, np.sin(KNUCKLE)])
ACROSS = np.array([0.0, -1.0, 0.0])
LOCAL = np.stack([ACROSS, LENGTH, UP])
ORIGIN = np.array([0.0, 0.0, 0.093])
CENTERS = np.array([-0.0303, -0.010, 0.0103, 0.03110])
TASKS = ("walk", "toss", "prop", "cards")


def frame(ang=0.0):
    return (Rotation.from_rotvec(ang * LENGTH) * Rotation.from_matrix(LOCAL.T)).as_quat(
        scalar_first=True
    )


def local(p):
    return (p - ORIGIN) @ LOCAL.T


def coin_shape(radius=RADIUS, half=HALF):
    ring = np.arange(32) * np.pi / 16
    return np.array(
        [
            (r * np.cos(t), r * np.sin(t), z)
            for r, z in [
                (radius - 0.00038, -half),
                (radius, -half + 0.00038),
                (radius, half - 0.00038),
                (radius - 0.00038, half),
            ]
            for t in ring
        ]
    )


def mesh(root, name, points):
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name=name,
        inertia="convex",
        vertex=" ".join(map(str, np.ravel(points))),
    )


def free(root, key):
    obj = ET.SubElement(root.find("worldbody"), "body", name=key, pos=".03 0 .15")
    ET.SubElement(obj, "freejoint", name=f"free_{key}")
    return obj


def specimen(kind, audit=False, *, as_xml=False):
    root = wave_xml()
    opt = root.find("option")
    gravity = -9.81 * UP if kind == "walk" else np.array([-9.81, 0, 0])
    opt.set("gravity", " ".join(map(str, gravity)))
    kw = {
        "priority": "1",
        "solref": ".003 1",
        "condim": "4",
        "friction": ".82 .0002 .00005",
    }
    if kind in ("toss", "walk"):
        obj = free(root, "coin")
        mesh(root, "token", coin_shape())
        ET.SubElement(
            obj,
            "geom",
            type="mesh",
            mesh="token",
            mass=".012",
            name="coin",
            rgba=".97 .64 .16 1",
            **kw,
        )
    elif kind == "prop":
        obj = free(root, "prop")
        # A thick, flexible-looking, rounded stage prop. Two convex collision pieces.
        for name, y0, y1, width, mass, rgba in (
            ("grip", -0.069, -0.009, 0.008, 0.009, ".10 .23 .58 1"),
            ("leaf", -0.009, 0.074, 0.016, 0.010, ".27 .85 .84 1"),
        ):
            if name == "grip":
                outline = [
                    (-0.007, y0),
                    (0.007, y0),
                    (width, y0 + 0.004),
                    (width, y1),
                    (-width, y1),
                    (-width, y0 + 0.004),
                ]
            else:
                outline = [
                    (-0.011, y0),
                    (0.011, y0),
                    (width, y0 + 0.016),
                    (0.014, y1 - 0.030),
                    (0.008, y1 - 0.004),
                    (0.005, y1),
                    (-0.005, y1),
                    (-0.008, y1 - 0.004),
                    (-0.014, y1 - 0.03),
                    (-width, y0 + 0.016),
                ]
            mesh(root, name, [(x, y, z) for z in [-0.004, 0.004] for x, y in outline])
            ET.SubElement(
                obj,
                "geom",
                type="mesh",
                mesh=name,
                mass=str(mass),
                name=name,
                rgba=rgba,
                **kw,
            )
    elif kind == "cards":
        kw.update(solref=".0021 1", solimp=".979 .997 .00025")
        for key, tint in (("red", ".8 .06 .12 1"), ("black", ".10 .14 .22 1")):
            ET.SubElement(
                free(root, key),
                "geom",
                type="box",
                name=key,
                size=".0315 .044 .0006",
                mass=".005",
                rgba=tint,
                **kw,
            )
    else:
        raise ValueError(kind)
    if audit:
        s = ET.SubElement(root, "sensor")
        ET.SubElement(
            s, "contact", name="depth", data="dist", reduce="mindist", num="1"
        )
        for name in {
            "toss": ["coin"],
            "walk": ["coin"],
            "prop": ["leaf", "grip"],
            "cards": ["red", "black"],
        }[kind]:
            ET.SubElement(
                s,
                "contact",
                name=name,
                data="force",
                reduce="maxforce",
                num="1",
                geom1=name,
            )
    if as_xml:
        return root
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if kind == "cards" and not audit:
        # Resolve the thin packet at four substeps per logged millisecond.
        m.opt.timestep = 0.00025
        m.geom_solref[-2:, 0] = 0.00060
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_WARMSTART)
    assert m.neq == 0 and m.nu == 22 and np.all(m.actuator_trnid[:, 0] == np.arange(22))
    return m


def walk_hand():
    u = np.zeros(22)
    u[:5] = 0.53, -0.14, 0.32, -0.10, 0.42
    u[FE] = 0.30, 0.36, 0.245, 0.145
    u[SPLAY] = -0.018, 0.0, 0.012, 0.02
    u[PIP] = 1.3
    u[DIP] = 1.02
    return u


def walk_pose(u, x=-0.027, y=0.030, h=0.015, ang=0.0):
    return np.r_[u, ORIGIN + np.array([x, y, h]) @ LOCAL, frame(ang)]


def toss_hand():
    u = np.zeros(22)
    u[0] = 0.36
    u[FE] = -0.135
    return u


def toss_pose(u, z=0.177, y=0.019, h=0.006, angle=0.0, prop=False):
    normal = Rotation.from_rotvec(np.array([0.0, np.pi / 2 + angle, 0.0]))
    return np.r_[u, h, y, z, normal.as_quat(scalar_first=True)]
