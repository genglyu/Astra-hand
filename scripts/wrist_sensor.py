"""A small RGB module on the palm-facing side of the Wave wrist adapter.

All vectors in the optical calibration are expressed in the measured Wave
palm frame, in mm. Optical axes follow OpenCV (+x right, +y down, +z front).
The housing is a proposed design envelope, not a manufacturer's model.
"""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from t800_model import EXTENSION, LINK, mount, text
from wrist_profile import FOV, LOW, SIZE, UV, F, P, R

__all__ = [
    "CAM",
    "FOV",
    "LEFT_CAM",
    "LEFT_RIG",
    "LOW",
    "RIG",
    "SIZE",
    "UV",
    "F",
    "P",
    "R",
    "Reader",
    "attach",
    "parts",
    "project",
    "spec",
]

CAM = "palm_rgb"
RIG = "camera_bracket"
LEFT_CAM = "left_palm_rgb"
LEFT_RIG = "left_camera_bracket"


def project(xyz, origin=P):
    local = (xyz - origin) @ R
    return UV + F * local[..., :2] / local[..., 2:]


def parts(origin=P, *, flange=False):
    """Connected stem, PCB housing and objective, all with collision and mass."""
    center = origin - R[:, 2] * 8.0
    start = center.copy()
    start[:2] *= (20.0 if flange else 11.0) / np.linalg.norm(start[:2])
    if flange:
        start[2] = -2.75
    return start, center, origin - R[:, 2] * 1.55


def attach(root, *, low=False, left=False, flange=False):
    def quat(A):
        return text(Rotation.from_matrix(A).as_quat(scalar_first=True))

    origin = LOW if low else P
    start, center, lens = parts(origin, flange=flange)
    prefix = "left_" if left else ""
    link = "LINK_WRIST_ROLL_L" if left else LINK
    axes = R
    if left:
        mirror = np.diag([1.0, -1.0, 1.0])
        # Flip the optical Y convention to keep the extrinsic a proper
        # rotation after mirroring. Save raw, unflipped RGB in all cases.
        origin, start, center, lens = (
            mirror @ v for v in (origin, start, center, lens)
        )
        axes = mirror @ R @ mirror
    parent = root.find(f".//body[@name='{link}']")
    B = mount(left=left)
    # Use a fixed branch of the adapter. Do not modify the Wave hand mesh
    # or its original mass properties and joint indices.
    c = ET.SubElement(
        parent, "body", name=prefix + RIG, quat=quat(B), pos=text(B[:, 2] * EXTENSION)
    )
    ET.SubElement(
        c,
        "geom",
        type="capsule",
        name=prefix + "rig_arm",
        fromto=text(np.r_[start, center] * 0.001),
        size=".0025" if flange else ".003",
        mass=".003",
        group="1",
        rgba=".14 .20 .27 1",
    )
    ET.SubElement(
        c,
        "geom",
        type="box",
        name=prefix + "rig_body",
        quat=quat(axes),
        pos=text(center * 0.001),
        size=".007 .007 .005",
        mass=".004",
        group="1",
        rgba=".08 .55 .50 1",
    )
    ET.SubElement(
        c,
        "geom",
        type="cylinder",
        name=prefix + "rig_lens",
        quat=quat(axes),
        pos=text(lens * 0.001),
        size=".0045 .00145",
        mass=".001",
        group="1",
        rgba=".05 .06 .09 1",
    )
    ET.SubElement(
        c,
        "camera",
        name=prefix + CAM,
        quat=quat(axes @ np.diag([1.0, -1.0, -1.0])),
        pos=text(origin * 0.001),
        fovy=str(FOV),
    )
    return root


def spec(m):
    origin = m.cam_pos[m.camera(CAM).id] * 1000.0
    return {
        "optical_center_mm": origin.round(9).tolist(),
        "optical_to_palm": R.tolist(),
        "vertical_field_deg": FOV,
        "sensor_px": list(SIZE),
        "focal_px": float(F),
        "housing_mm": [14.0, 14.0, 10.0],
        "added_g": float(m.body(RIG).mass[0] * 1000.0),
    }


class Reader:
    """A separate renderer. Only its RGB bytes leave this class."""

    def __init__(self, m, camera=CAM):
        self.camera = camera
        self.m = m
        self.d = mj.MjData(m)
        w, h = SIZE
        m.vis.global_.offwidth, m.vis.global_.offheight = SIZE
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.52
        m.vis.headlight.diffuse[:] = 0.64
        m.vis.headlight.specular[:] = 0.28
        # MuJoCo scales the near plane by stat.extent. Default head
        # clipping would hide the fingers closest to the wrist.
        m.vis.map.znear = 0.001
        self.opt = mj.MjvOption()
        self.opt.geomgroup[2:] = 0
        self.opt.sitegroup[:] = 0
        self.r = mj.Renderer(m, width=w, height=h)

    def read(self, q):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        self.r.update_scene(self.d, camera=self.camera, scene_option=self.opt)
        return self.r.render()

    def close(self):
        self.r.close()
