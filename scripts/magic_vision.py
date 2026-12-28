"""Read calibrated RGB only. Dynamic prop coordinates never enter estimation."""

from contextlib import nullcontext
from os import PathLike

import mujoco as mj
import numpy as np
from chop_camera import FOCAL, UV, Camera
from chop_pickup import calibration
from t800_model import PALM


def palm_pose(m, q):
    d = mj.MjData(m)
    d.qpos[:58] = q[:58]
    mj.mj_kinematics(m, d)
    palm = d.body(PALM)
    return palm.xpos.copy(), palm.xmat.reshape(3, 3).copy()


def pixel_plane(xy, R, org, anchor, frame):
    """Ray to plane intersections in millimetres in a nominal task frame."""
    beams = np.c_[(xy - UV) / FOCAL, np.ones(len(xy))] @ R.T
    normal = frame[:, 2]
    t = ((anchor - org) @ normal) / (beams @ normal)
    return (org + beams * t[:, None] - anchor) @ frame * 1e3


class Eye:
    def __init__(self, m, visual, saved=None):
        self.m = m
        self.visual = visual
        self.saved = saved
        self.photos = {}
        self.cam = None

    def read(self, q, tag, side="left"):
        if self.saved is None:
            if self.cam is None:
                self.cam = Camera(self.visual())
            rgb, R, o = self.cam.image(q, side)
        else:
            R, o = calibration(self.m, q, side)
            source = (
                np.load(self.saved)
                if isinstance(self.saved, (str, PathLike))
                else nullcontext(self.saved)
            )
            with source as src:
                np.testing.assert_array_equal(src[tag + "_R"], R)
                np.testing.assert_array_equal(src[tag + "_org"], o)
                rgb = src[tag]
        self.photos.update({tag: rgb, tag + "_R": R, tag + "_org": o})
        return rgb, R, o

    def close(self):
        if self.cam is not None:
            self.cam.close()
            self.cam = None


def rise(rgb, R, o, palm, grip):
    """Compare the free top edge with the visible rim, across 10 lateral bins."""
    P, Q = palm
    base = P + Q @ grip[:3] * 0.001
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    ivory = (
        (r > 105) & (g > 0.79 * r) & (g < 0.94 * r) & (b > 0.52 * r) & (b < 0.72 * r)
    )
    blue = (b > 52) & (b > 1.45 * g) & (g > 1.65 * r)

    def upper(mask):
        y, x = np.nonzero(mask)
        coords = pixel_plane(np.c_[x + 0.5, y + 0.5], R, o, base, Q)
        heights = []
        for s in np.arange(-25.0, 25.0, 5.0):
            a, t = coords[:, :2].T
            hit = t[(s <= a) & (a < s + 5.0) & (t >= 24.0) & (t <= 104.0)]
            heights.append(np.percentile(hit, 99) if len(hit) > 5 else np.nan)
        return np.array(heights)

    card, lip = upper(ivory), upper(blue)
    valid = np.isfinite(card + lip) & (lip > 32.0) & (lip < 58.0)
    diff = (card - lip)[valid]
    exposed = float(np.median(diff)) if len(diff) else None
    noise = float(np.ptp(diff)) if len(diff) else None
    return {
        "accepted": bool(len(diff) >= 8 and 29.0 < exposed < 44.0 and noise < 4.5),
        "strips": len(diff),
        "visible_mm": exposed,
        "span_mm": noise,
    }
