"""Contact regression for changing the ballast of an already compiled pen."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from pen_lab import configure, xml
from scipy.spatial.transform import Rotation


def bench(*z):
    tree = xml(*z)
    # Two separate dynamic probes. Each carries two geoms, as a fingertip
    # with its elastomer does. A single primitive can bypass BVH filtering.
    for i, s in enumerate([1, -1]):
        body = ET.SubElement(
            tree.find("worldbody"), "body", pos=f"0 .0105 {1 + s * 0.061}"
        )
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="sphere", size=".005", name="probe" + str(i))
        ET.SubElement(body, "geom", type="sphere", size=".004", pos=".02 0 0")
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def test_pose(m, rot):
    d = mj.MjData(m)
    orientation = rot.as_quat(scalar_first=True)
    origin = np.array([0.12, -0.06, 1.0])
    for j, x in enumerate(
        [[0.0, 0.0, 0.0], [0.0, 0.0105, 0.061], [0.0, 0.0105, -0.061]]
    ):
        d.qpos[22 + j * 7 : 29 + j * 7] = np.r_[origin + rot.apply(x), orientation]
    mj.mj_forward(m, d)
    dists = sorted(c.dist for c in d.contact if m.geom("barrel").id in c.geom)
    mj.mj_step(m, d, nstep=12)
    return np.array(dists), d.qpos.copy()


def bounds(m):
    return m.bvh_aabb[m.body_bvhadr[m.body("pen").id]].copy()


def proof():
    designs = [
        (14.0, -14.0, 0.7),
        (14.0, 14.0, 0.7),
        (14.0, 0.0, 0.7),
        (9.6, -1.0, 1.035, 0.413),
        (21.0, 17.8, 0.356, 0.388),
        (14.0, -14.0, 0.7, 4 / 7, 54.0),
        (14.0, 14.0, 0.7, 4 / 7, 54.0),
    ]
    rotations = Rotation.from_rotvec(
        [
            [0, 0, 0],
            [np.pi / 2, 0, 0],
            [0, np.pi / 2, 0],
            [0, np.pi, 0],
            [0.45, -1.7, 0.635],
            [0.64, 0.25, -1.02],
        ]
    )
    trials = 0
    greatest = 0.0
    centered = bench(14.0, 0.0, 0.7)
    if centered.body_simple[centered.body("pen").id]:
        try:
            configure(centered, 14.0, 14.0, 0.7)
        except ValueError as e:
            assert "template" in str(e)
        else:
            raise AssertionError("Diagonal template accepted a moving centre")
    for template in (bench(), bench(14.0, -14.0, 0.7)):
        for z in designs:
            configure(template, *z)
            fresh = bench(*z)
            np.testing.assert_allclose(
                bounds(template), bounds(fresh), rtol=0, atol=1e-12
            )
            for rot in rotations:
                a, b = test_pose(template, rot)
                c, d = test_pose(fresh, rot)
                assert a.shape == c.shape == (2,)
                np.testing.assert_allclose(a, [-0.0005] * 2, rtol=0, atol=1e-12)
                np.testing.assert_allclose(a, c, rtol=0, atol=1.0e-12)
                greatest = max(greatest, float(abs(b - d).max()))
                trials += 1
    assert greatest < 1.0e-9, greatest
    return {
        "paired_contact_trials": trials,
        "poses": len(rotations),
        "layouts": len(designs),
        "max_qpos_error": greatest,
    }


if __name__ == "__main__":
    print(proof())
