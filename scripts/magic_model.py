"""Shared collision geometry and measurements for T800 sleight of hand."""

from xml.etree import ElementTree as ET

import mujoco as mj
from hand import ROOT, wave_xml
from scipy.spatial.transform import Rotation

OUT = ROOT / "outputs/v3/magic"


def compile_xml(root):
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.neq == 0 and m.nsensor == 0
    return m


def base_xml():
    x = wave_xml()
    x.find("option").attrib.update(timestep=".0005", impratio="8")
    return x


def euler(name, *values):
    return Rotation.from_euler(name, values, degrees=True).as_matrix().squeeze()


def vertices(m, j):
    mesh = m.mesh(m.geom_dataid[j])
    begin, n = int(mesh.vertadr[0]), int(mesh.vertnum[0])
    return m.mesh_vert[begin : begin + n].astype(float) * 1.0e3


class Hand:
    """Robot FK with the actual Wave convex collision pieces, in millimetres."""

    def __init__(self, xml=None):
        self.m = m = compile_xml(base_xml() if xml is None else xml)
        self.d = mj.MjData(m)
        self.keys = [
            i
            for i in range(m.ngeom)
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
            and (m.geom_contype[i] or m.geom_conaffinity[i])
        ]
        self.v = {i: vertices(m, i) for i in self.keys}

    def pose(self, q):
        self.d.qpos[:22] = q
        mj.mj_forward(self.m, self.d)

    def pts(self, i):
        return (
            self.v[i] @ self.d.geom_xmat[i].reshape(3, 3).T + self.d.geom_xpos[i] * 1000
        )
