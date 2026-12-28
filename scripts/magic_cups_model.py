"""Two free stackable cups, two ordinary free balls and a fixed table."""

from xml.etree import ElementTree as ET

import numpy as np
from magic_model import compile_xml, euler
from scipy.spatial.transform import Rotation as Rot
from t800_model import assemble, text
from wrist_sensor import attach

R = 27.0
K = 0.1
HT = 43.0
N = 18
PITCH = 25.0
WALL = K * PITCH
TOP = HT - WALL
G = np.r_[0.0, 0.0, 1.0]
ORD = ("lower", "cover", "seen", "hidden")
ORIGIN = np.r_[0.47, -0.29, 1.10]
UP = euler("z", 30.0)
X = UP[:, 0]
NEAR = ORIGIN - 0.056 * X
FAR = ORIGIN + 0.056 * X
RAD = 8.0


def quat(R):
    return Rot.from_matrix(R).as_quat(scalar_first=True)


def corners():
    return np.array(
        [
            euler("z", 360.0 / N * (i + 0.5))
            @ np.array([(R - K * z) / np.cos(np.pi / N), 0.0, z])
            for z in (0.0, HT)
            for i in range(N)
        ]
    )


def model(
    visual=False,
    dt=0.0005,
    density=1050.0,
    mu=0.22,
    r=RAD,
    friction_pad=0.88,
    ref=0.0017,
    im=12.0,
    ball=0.0011,
    low=False,
):
    root = attach(assemble("empty", visual, dual=False), low=low)
    root.find("option").attrib.update(
        timestep=str(dt), integrator="implicit", impratio=str(im), iterations="32"
    )
    world = root.find("worldbody")
    asset = root.find("asset")
    for k in root.findall(".//geom[@class='elastomer_geom']"):
        k.attrib.update(
            priority="3",
            friction=text([friction_pad, 0.0013, 0.0001]),
            solref=".002 1",
            solimp=".94 .996 .0004",
        )
    ET.SubElement(
        world,
        "geom",
        name="table",
        size=".24 .20 .014",
        pos=text(ORIGIN - [0, 0, 0.014]),
        type="box",
        quat=text(quat(UP)),
        rgba=".16 .25 .31 1",
        priority="2",
        condim="4",
        friction=".52 .001 .00001",
        solref=text([ref, 1.0]),
        solimp=".94 .997 .0004",
    )
    angle = np.pi / N
    sector = np.array(
        [
            [a, s * a * np.tan(angle), z]
            for z in [0.0, TOP]
            for a in [R - K * z, R - K * z - WALL]
            for s in (-1.0, 1.0)
        ]
    )
    cap = np.array(
        [
            euler("z", 360.0 / N * (i + 0.5))
            @ np.r_[(R - K * z) / np.cos(angle), 0.0, z]
            for i in range(N)
            for z in (TOP, HT)
        ]
    )
    for name, cloud in zip(("section", "disk"), (sector, cap)):
        ET.SubElement(asset, "mesh", name=name, vertex=text(cloud.ravel() * 0.001))
    # Adjacent mesh sectors share boundary faces. Their union has no
    # radial seams or hidden bottom plate. Both cups use identical shapes.
    for name in ORD:
        body = ET.SubElement(world, "body", name=name)
        ET.SubElement(body, "freejoint")
        if name in ORD[:2]:
            for i in range(N + 1):
                ET.SubElement(
                    body,
                    "geom",
                    type="mesh",
                    mesh="section" if i < N else "disk",
                    name=name + "_" + str(i),
                    quat=text(quat(euler("z", 360.0 / N * i))),
                    rgba=".07 .28 .51 1",
                    density=str(density),
                    priority="1",
                    condim="4",
                    friction=text([mu, 0.00021, 0.000012]),
                    solref=text([ref, 1.0]),
                    solimp=".94 .997 .0004",
                )
        else:
            ET.SubElement(
                body,
                "geom",
                type="sphere",
                name=name,
                size=str(r * 0.001),
                mass=str(ball),
                priority="4",
                condim="6",
                friction="1.25 .001 .0014",
                rgba=".95 .11 .055 1",
                solref=".0024 1",
                solimp=".91 .989 .00038",
            )
    return compile_xml(root)
