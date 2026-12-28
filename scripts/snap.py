"""Snap change. The audience sees the positive local Z of two distinct, face-forward cards."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import ROOT, wave_xml
from scipy.spatial.transform import Rotation

CACHE = ROOT / ".cache/snap"
OUT = ROOT / "outputs/v3/snap"
NAMES = ("red", "black")
PADS = (40, 58, 76)
TIPS = ("thumb", "index", "middle")
REST = np.array(
    [
        1.38,
        -0.08,
        0.32,
        -0.03,
        0.39,
        0.42,
        0.0,
        1.16,
        0.42,
        0.41,
        0.0,
        1.19,
        0.45,
        0.94,
        0.04,
        1.35,
        0.90,
        0.0,
        1.05,
        0.07,
        1.32,
        0.87,
    ]
)


def model(
    size=(63.0, 88.0, 1.0),
    mass=4.0,
    dt=0.00025,
    friction=0.21,
    grip=1.05,
    torsion=0.003,
    roll=0.00045,
    audit=False,
    as_xml=False,
):
    x = wave_xml()
    x.find("option").set("timestep", str(dt))
    x.find("option").set("gravity", "0 -9.81 0")
    for name, color in zip(NAMES, [".90 .04 .09 1", ".07 .18 .25 1"]):
        body = ET.SubElement(x.find("worldbody"), "body", name=name, pos=".4 0 .15")
        ET.SubElement(body, "freejoint", name="free_" + name)
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            mass=str(mass * 0.001),
            size=" ".join(str(r * 0.0005) for r in size),
            rgba=color,
            priority="1",
            condim="6",
            solref=f"{max(2.1 * dt, 0.00055)} 1",
            solimp=".95 .995 .0002",
            friction=f"{grip} {torsion} {roll}",
        )
    contact = x.find("contact")
    if contact is None:
        contact = ET.SubElement(x, "contact")
    ET.SubElement(
        contact,
        "pair",
        geom1="red",
        geom2="black",
        condim="3",
        friction=f"{friction} {friction} .0001 .00001 .00001",
        solref=f"{max(2.1 * dt, 0.00053)} 1",
        solimp=".98 .998 .00015",
    )
    if audit:
        s = ET.SubElement(x, "sensor")
        ET.SubElement(s, "contact", name="over", data="dist", reduce="mindist", num="1")
        for a in NAMES:
            for finger in TIPS:
                ET.SubElement(
                    s,
                    "contact",
                    name=f"{a}_{finger}",
                    data="force",
                    reduce="maxforce",
                    num="1",
                    geom1=a,
                    body2=f"right_{finger}_DP",
                )
        if audit == "tips":
            geoms = [e for e in x.find("worldbody").iter("geom")]
            for part in TIPS:
                key = next(
                    e.get("name")
                    for e in geoms
                    if f"right_{part}_elastomer" in e.get("name", "")
                )
                ET.SubElement(s, "framepos", objtype="geom", objname=key)
        ET.SubElement(
            s,
            "contact",
            name="gap",
            data="dist",
            reduce="mindist",
            num="1",
            geom1="red",
            geom2="black",
        )
    if as_xml:
        return x
    m = mj.MjModel.from_xml_string(ET.tostring(x, encoding="unicode"))
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_WARMSTART)
    assert (
        m.nq == 36
        and m.nu == 22
        and m.neq == 0
        and np.all(m.actuator_trnid[:, 0] == np.arange(22))
    )
    if audit == "tips":
        assert tuple(m.sensor_objid[-4:-1]) == PADS
    assert all("elastomer" in m.geom(j).name for j in PADS)
    return m


def rotation(theta=0.72, roll=0.0, yaw=0.0):
    return Rotation.from_euler("YXZ", [-theta, roll, yaw]).as_matrix()


def pose(hand, R, corner, size, clearance=0.03, offset=(0.0, 0.0)):
    w, h, th = size
    quat = Rotation.from_matrix(R).as_quat(scalar_first=True)
    gap = 0.5 * (th + clearance)
    p = corner + R @ np.array([0.5 * w, 0.5 * h, gap])
    q = corner + R @ np.array([0.5 * w + offset[0], 0.5 * h + offset[1], -gap])
    return np.r_[hand, p * 0.001, quat, q * 0.001, quat]


def verts(m, j):
    mesh = m.geom_dataid[j]
    k = m.mesh_vertadr[mesh]
    return m.mesh_vert[k : k + m.mesh_vertnum[mesh]].astype(float) * 1000


def fk(m, d, u):
    d.qpos[:22] = u
    mj.mj_kinematics(m, d)
    mj.mj_camlight(m, d)
    for j in PADS:
        bi = m.geom_bodyid[j]
        r = d.xmat[bi].reshape(3, 3)
        d.geom_xpos[j] = d.xpos[bi] + r @ m.geom_pos[j]
        d.geom_xmat[j] = (
            r @ Rotation.from_quat(m.geom_quat[j], scalar_first=True).as_matrix()
        ).ravel()


def points(d, j, mesh):
    return mesh @ d.geom_xmat[j].reshape(3, 3).T + d.geom_xpos[j] * 1000


def contacts(m, d):
    return [
        (int(row.geom1), int(row.geom2), round(float(-row.dist * 1e3), 4))
        for row in d.contact
    ]


def explicit(m, q):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    return d
