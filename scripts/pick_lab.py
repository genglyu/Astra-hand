"""Randomized contact training fixture for opposed tripod grips.

Only the arm is reduced (to a mass and one driven vertical slide). All
Wave joints, collision hulls, limits and masses stay as in the T800 model.
Lengths used by the curriculum are mm. Time is in ms.
"""

from copy import copy
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout
from pen_lab import configure, xml
from pick_shape import FIRMWARE, frame, load, yaw
from scipy.spatial.transform import Rotation
from t800_model import PALM, text

TABLE = {
    "name": "table",
    "type": "box",
    "priority": "1",
    "solref": ".003 1",
    "friction": ".65 .0005 .0001",
    "condim": "4",
    "rgba": ".36 .395 .45 1",
}
LIFT = 85
TOUCH = 200
PROBE = 440
DONE = 1020
HEIGHT_GAIN = 25000.0


def table(root, z=0, x=0.0, length=0.9, width=1.25):
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        pos=text([x, 0, z - 0.03]),
        size=text([length * 0.5, width * 0.5, 0.03]),
        **TABLE,
    )


def taxels(root, side="right"):
    """Binary fingertip switches in deployment. No contact partner is encoded."""
    sn = root.find("sensor")
    if sn is None:
        sn = ET.SubElement(root, "sensor")
    for digit in ("thumb", "index", "middle"):
        name = f"{side}_{digit}_pad"
        tip = root.find('.//body[@name="' + side + "_" + digit + '_DP"]')
        ET.SubElement(
            tip,
            "site",
            name=name,
            type="sphere",
            size=".037",
            rgba="0 0 0 0",
            group="4",
        )
        ET.SubElement(sn, "touch", name=name, site=name)


def fixture(tilt=88):
    root = xml()
    body = root.find('.//body[@name="' + PALM + '"]')
    R = frame(tilt)
    body.set("quat", text(Rotation.from_matrix(R).as_quat(scalar_first=True)))
    body.set("pos", "0 0 0")
    ET.SubElement(
        body, "joint", type="slide", name="stage", axis=text(R[2]), armature=".65"
    )
    ET.SubElement(
        root.find("actuator"),
        "position",
        name="lift",
        joint="stage",
        kp=str(HEIGHT_GAIN),
        kv="355",
    )
    table(root)
    taxels(root)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.nq == 30 and m.nv == 29 and m.nu == 23 and m.joint(0).name == "stage"
    return m


def curve(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def trial(grip, lateral=0.0, axial=0.0, angle=0.0, height=0.0, approach=25):
    x = np.zeros(60)
    x[1] = 0.001 * (grip.xyz[2] + height + approach)
    x[2:24] = grip.pre
    p = grip.xyz.copy()
    p[2] = 6.12
    x[24:27] = (p + yaw(grip.yaw) @ np.r_[lateral, axial, 0.0]) * 0.001
    x[27:31] = Rotation.from_matrix(
        yaw(grip.yaw + angle) @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    ).as_quat(scalar_first=True)
    return x


def path(grip, weight, height=0.0, effort=0.7):
    t = np.arange(DONE)
    u = np.zeros((len(t), 23))
    u[:, :22] = (
        grip.pre
        + grip.sag
        + curve((t[:, None] - TOUCH) / 140) * (grip.close - grip.pre)
        + curve((t[:, None] - 310) / 110) * (grip.load * effort)
    )
    u[:, 22] = (
        grip.xyz[2]
        + height
        + 25 * (1 - curve(t / 190))
        + LIFT * curve((t - PROBE) / 320)
    ) * 0.001 + weight / HEIGHT_GAIN
    return u


class Jig:
    def __init__(self, jobs=8, tilt=88):
        m = self.m = fixture(tilt)
        self.pool = Rollout(nthread=jobs)
        self.ds = [mj.MjData(m) for _ in range(jobs)]
        self.const = mj.MjData(m)
        self.bodies = []
        self.weight = m.body_subtreemass[m.body(PALM).id] * 9.81
        self.gain = m.actuator_gainprm[:22, 0].copy()
        self.limits = FIRMWARE.T.copy()

    def prepare(self, configs):
        while len(self.bodies) < len(configs):
            self.bodies.append(copy(self.m))
        ms = self.bodies[: len(configs)]
        for m, z in zip(ms, configs):
            configure(m, *z, d=self.const)
        return ms

    def close(self):
        self.pool.close()

    def run(self, ms, initial, targets):
        return self.pool.rollout(ms, self.ds, initial, targets)


def check(pathname):
    bench = Jig()
    try:
        from spin import SPEED

        m = bench.m
        d = bench.const
        for theta, g in load(pathname).items():
            cfg = [(14, s, 0.7) for s in [-14, 14] for y in (-2, 0, 2)]
            u = path(g, bench.weight)
            x = np.array([trial(g, y) for _ in range(2) for y in (-2, 0, 2)])
            ms = bench.prepare(cfg)
            st, r = bench.run(ms, x, np.repeat(u[None], len(x), axis=0))
            d.qpos[:] = x[0, 1:31]
            d.qpos[1:23] = g.close
            d.qpos[0] = g.xyz[2] * 0.001
            d.qpos[23:26] = trial(g)[24:27]
            mj.mj_forward(m, d)
            contacts = " ".join(
                f"{c.geom1},{c.geom2}={c.dist * 1e3:.2f}"
                for c in d.contact
                if 57 not in c.geom
            )
            print(
                theta,
                np.round(st[:, -1, 26] * 1000, 1),
                round((abs(st[:, :, 32:54]) / SPEED).max(), 3),
                round(-1000 * r[:, :, 0].min(), 2),
                contacts,
            )
    finally:
        bench.close()


if __name__ == "__main__":
    import sys

    check(sys.argv[1])
