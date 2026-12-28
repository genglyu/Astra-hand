"""Contact model for two freely held chopsticks and a rigid bite-size block."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import ROOT, wave_xml
from scipy.spatial.transform import Rotation
from t800_model import assemble, text

CACHE = ROOT / ".cache/chop"
OUT = ROOT / "outputs/v3/standard"
NAMES = ("near", "far")
RADIUS = 0.004
LENGTH = 0.204
MASS = 0.0085
EDGE = 0.024
WEIGHT = 0.0058


def shaft(world, name, radius=RADIUS, mass=MASS):
    stick = ET.SubElement(world, "body", name=name)
    ET.SubElement(stick, "freejoint", name=name + "_free")
    color = "0.91 0.61 0.33 1" if name == "near" else ".75 .39 .16 1"
    ET.SubElement(
        stick,
        "geom",
        name="bamboo_" + name,
        type="capsule",
        size=text([radius, LENGTH / 2 - radius]),
        rgba=color,
        mass=str(mass),
        solref=".003 1",
        solimp=".92 .98 .001",
        priority="1",
        condim="6",
        friction="0.94 0.002 0.00035",
    )
    return stick


def block(world, p, edge=EDGE, weight=WEIGHT):
    bite = ET.SubElement(world, "body", name="bite", pos=text(p))
    ET.SubElement(bite, "freejoint", name="bite_free")
    ET.SubElement(
        bite,
        "geom",
        name="morsel",
        type="box",
        size=text([edge / 2] * 3),
        mass=str(weight),
        rgba="1 .42 .075 1",
        solref=".003 1",
        solimp=".92 .98 .001",
        priority="2",
        condim="6",
        friction=".68 .0006 .00012",
    )
    return bite


def model(
    robot=False,
    visual=False,
    gravity=(-9.81, 0, 0),
    table=None,
    target=None,
    radius=RADIUS,
    mass=MASS,
    edge=EDGE,
    weight=WEIGHT,
    dt=0.0005,
    as_xml=False,
):
    root = assemble("empty", visual, dual=False) if robot else wave_xml()
    o = root.find("option")
    o.set("timestep", str(dt))
    o.set("impratio", "8")
    if not robot:
        o.set("gravity", text(gravity))
    world = root.find("worldbody")
    for name in NAMES:
        shaft(world, name, radius, mass)
    if table is not None:
        center = np.asarray(table)
        ET.SubElement(
            world,
            "geom",
            name="table",
            pos=text(center - [0, 0, 0.018]),
            size=".204 .281 .018",
            type="box",
            rgba=".25 .30 .37 1",
            solref=".003 1",
        )
        block(world, target, edge, weight)
    if as_xml:
        return root
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.neq == m.nsensor == 0 and m.nu == (58 if robot else 22)
    return m


def rod(center, direction):
    v = np.asarray(direction) / np.linalg.norm(direction)
    b = np.cross([0, 1, 0], v)
    b /= np.linalg.norm(b)
    return np.r_[
        center,
        Rotation.from_matrix(np.column_stack([b, np.cross(v, b), v])).as_quat(
            scalar_first=True
        ),
    ]
