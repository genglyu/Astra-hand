"""Passive tabletop pen, dual T800, full contact dynamics and RGB capture."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import table_vision as tv
from dual_trial import NATIVE_GAIN, SIGNS
from hand import ROOT
from optics import paint
from pen_lab import configure
from pick_lab import table, taxels
from pick_shape import TAIL
from scipy.spatial.transform import Rotation
from t800_dual import AL, AR, LH, NATIVE, NQ, RH
from t800_model import assemble, text
from t800_trial import gains

OUT = ROOT / "outputs/v5"
X_BOUNDS = (0.157, 0.817)
Y_BOUND = 0.585
NEUTRAL = np.r_[
    1.19, -0.08, 0.38, 0.09, 0.23, 0.57, -0.06, 0.76, 0.29, 0.65, 0.04, 0.64, 0.34, TAIL
]
PARK = np.array([-0.10, -0.64, -1.12, -2.10, 0.40, 0.0, -0.04])
MOTORS = [RH, LH]
ARMS = [AR, AL]


def scene(visual=False, *, moving=False):
    root = assemble("pen", visual, dual=True)
    world = root.find("worldbody")
    table(root, tv.DECK, np.mean(X_BOUNDS), X_BOUNDS[1] - X_BOUNDS[0], 2 * Y_BOUND)
    # The work surface also dissipates rolling, unlike the light training fixture.
    root.find("option").set("timestep", ".0005")
    world.find("geom[@name='table']").attrib.update(
        condim="6", priority="2", solref=".0018 1"
    )
    if moving:
        # A disturbance fixture only. Neither axis is wired to the robot.
        surface = world.find("geom[@name='table']")
        world.remove(surface)
        deck = ET.SubElement(world, "body", name="shake_table")
        ET.SubElement(
            deck,
            "inertial",
            pos=".487 0 .97",
            mass="12",
            diaginertia="1.3725 .4392 1.8045",
        )
        for name, vector in zip(["desk_x", "desk_y"], ["1 0 0", "0 1 0"]):
            ET.SubElement(deck, "joint", name=name, type="slide", axis=vector)
            ET.SubElement(
                root.find("actuator"),
                "position",
                name=name + "_motor",
                joint=name,
                kp="48000",
                kv="1450",
                forcerange="-300 300",
            )
        deck.append(surface)
    taxels(root)
    taxels(root, "left")
    world.find("geom[@name='floor']").set("contype", "2")
    barrel = world.find(".//geom[@name='barrel']")
    barrel.set("conaffinity", "3")
    barrel.set("rgba", ".11 .14 .16 1")
    ET.SubElement(
        world,
        "camera",
        name="table_rgb",
        pos=text(tv.CAM),
        xyaxes="0 -1 0 1 0 0",
        fovy=str(np.rad2deg(2 * np.arctan(0.5 * tv.H / tv.FX))),
    )
    return root


def build(visual=False, *, moving=False):
    m = mj.MjModel.from_xml_string(
        ET.tostring(scene(visual, moving=moving), encoding="unicode")
    )
    assert (
        m.nu == NQ + 2 * moving
        and m.nq == NQ + 7 + 2 * moving
        and not m.neq
        and m.nsensor == 6
        and m.opt.timestep == 0.0005
    )
    np.testing.assert_array_equal(m.actuator_trnid[:NQ, 0], np.r_[RH, LH, NATIVE])
    np.testing.assert_array_equal(m.opt.gravity, [0.0, 0.0, -9.81])
    return m


def parked():
    q = np.zeros(NQ)
    q[AR] = PARK
    q[AL] = PARK * SIGNS
    q[RH] = q[LH] = NEUTRAL
    return q


def reset(
    m, d, position, angle, z=(14.0, 14.0, 0.7), *, start=None, height=0.0062, roll=0.0
):
    """The only scene initialization point. Angles are directed, in radians."""
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:NQ] = parked() if start is None else start
    d.qpos[NQ : NQ + 3] = [*position[:2], tv.DECK + height]
    d.qpos[NQ + 3 : NQ + 7] = Rotation.from_euler(
        "ZYZ", [angle, np.pi / 2, roll]
    ).as_quat(scalar_first=True)
    mj.mj_forward(m, d)


class Camera:
    def __init__(self, m):
        self.m = m
        m.vis.global_.offwidth = max(tv.W, m.vis.global_.offwidth)
        m.vis.global_.offheight = max(tv.H, m.vis.global_.offheight)
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.56
        m.vis.headlight.diffuse[:] = 0.54
        m.vis.headlight.specular[:] = 0.15
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.r = mj.Renderer(m, height=tv.H, width=tv.W)
        self.d = mj.MjData(m)

    def read(self, q, region=None):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        self.r.update_scene(self.d, camera="table_rgb", scene_option=self.opt)
        sc = self.r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        paint(sc, q[NQ - 22 : NQ + 7], dense=True)
        if region is None:
            return self.r.render()
        # Read the same projection and pixel grid. Only transfer the requested ROI.
        x, y, w, h = map(int, region)
        if not (0 <= x < x + w <= tv.W and 0 <= y < y + h <= tv.H):
            raise ValueError("ROI outside sensor")
        r = self.r
        if not hasattr(r, "_mjr_context"):
            return r.render()[y : y + h, x : x + w].copy()
        if r._gl_context:
            r._gl_context.make_current()
        mj.mjr_render(mj.MjrRect(0, 0, tv.W, tv.H), sc, r._mjr_context)
        pixels = np.empty((h, w, 3), dtype=np.uint8)
        mj.mjr_readPixels(
            pixels, None, mj.MjrRect(x, tv.H - y - h, w, h), r._mjr_context
        )
        return pixels[::-1].copy()

    def close(self):
        self.r.close()


class Drive:
    """1 kHz native joint tracking. The free pen contributes no feedforward."""

    def __init__(self, m, d):
        self.m, self.d = m, d
        self.kp, self.kd = (a[NATIVE_GAIN] for a in gains())
        self.max = m.actuator_forcerange[44:NQ, 1]
        self.accel = np.zeros(m.nv)
        self.feed = np.zeros(m.nv)
        self.clips = 0
        self.first_clip = None
        self.filter = None

    def step(self, reference, velocity, acceleration, motors):
        m, d = self.m, self.d
        self.accel[NATIVE] = acceleration
        mj.mj_mulM(m, d, self.feed, self.accel)
        error = velocity - d.qvel[NATIVE]
        if self.filter is not None:
            error = self.filter.update(error)
        tau = (
            self.kp * (reference - d.qpos[NATIVE])
            + self.kd * error
            + d.qfrc_bias[NATIVE]
            + self.feed[NATIVE]
        )
        self.clips += int(np.sum(abs(tau) > self.max))
        if self.clips and self.first_clip is None:
            self.first_clip = round(d.time * 1e3)
        d.ctrl[44:NQ] = np.clip(tau, -self.max, self.max)
        d.ctrl[:44] = motors
        mj.mj_step(m, d)
