"""Three pairs of opposed light guides on the non-moving palm.

Axes in mm in the Wave frame. A geometry-only optical model, not estimates
of absolute photocurrent. No depth, geometry index or object ID is returned.
"""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from t800_model import PALM, text

RACK = "palm_optics"
# x normal to palm, z toward fingers, y of inner surfaces, mm
WIDE = np.array(
    [[21.18, 60.0, -18.0, 22.0], [21.18, 76.0, -18.9, 31.5], [25.0, 76.0, -18.9, 31.5]]
)
LANES = WIDE.copy()
LANES[0] = [21.12, 67.0, -19.35, 29.0]
VISIBLE = np.array([1, 1, 0, 0, 0, 0], np.uint8)
APERTURE = np.array([[0.0, 0.0], [0.22, 0.0], [-0.22, 0.0], [0.0, 0.22], [0.0, -0.22]])


def blocks(lanes=LANES):
    for j, (x, z, a, b) in enumerate(lanes):
        for i, y in enumerate((a, b)):
            sz = np.array([(x + 0.55 - (21.73 if j == 2 else 17.0)) / 2, 0.54, 0.79])
            center = np.array([x + 0.55 - sz[0], y + (-1 if i == 0 else 1) * sz[1], z])
            yield f"window_{j}_{i}", center, sz


def install(root, wide=False):
    palm = root.find(f".//body[@name='{PALM}']")
    rack = ET.SubElement(palm, "body", name=RACK)
    for name, p, size in blocks(WIDE if wide else LANES):
        ET.SubElement(
            rack,
            "geom",
            type="box",
            name=name,
            pos=text(p * 0.001),
            size=text(size * 0.001),
            group="1",
            mass=".00004",
            rgba=".02 .57 .58 1",
        )
    return root


class Curtain:
    def __init__(self, m, wide=False):
        self.lanes = WIDE if wide else LANES
        self.m = m
        self.d = mj.MjData(m)
        self.h = m.body(PALM).id

    def read(self, q, shift=(0.0, 0.0)):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        R = self.d.xmat[self.h].reshape(3, 3)
        p = self.d.xpos[self.h]
        counts = []
        for x, z, start, end in self.lanes:
            n = 0
            for dx, dz in APERTURE + shift:
                ray = p + R @ np.array([x + dx, start + 0.025, z + dz]) * 0.001
                dist = mj.mj_ray(self.m, self.d, ray, R[:, 1], VISIBLE, True, -1, None)
                n += int(0.0 <= dist < 0.001 * (end - start - 0.05))
            counts.append(n)
        return counts
