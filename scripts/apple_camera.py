"""Two small visual fiducials near the apple shoulder, observed from above the palm."""

import mujoco as mj
import numpy as np
from cameras import FOCAL, HEIGHT, WIDTH
from marker_camera import GROUPS
from scipy.spatial.transform import Rotation
from shape import MARKS, NORM

FRAME_MS = 20
DELAY_MS = 20
MAX_CYCLES = 15
EYE = np.array([0.48, -0.003, 0.080])


class TopCamera:
    """Simulated measurement process, separate from the policy."""

    def __init__(self, m, seed, *, marks=MARKS, normals=NORM):
        self.marks, self.normals = marks, normals
        self.m = m
        self.d = mj.MjData(m)
        self.rng = np.random.default_rng(seed)
        self.exclude = m.body("item").id
        self.records = []
        self.hit = np.empty(1, np.int32)

    def capture(self, pose):
        rot = Rotation.from_quat(pose[25:29], scalar_first=True)
        points = pose[22:25] + rot.apply(self.marks)
        vec = EYE - points
        lens = np.linalg.norm(vec, axis=1)
        uv = -vec[:, 1:] * FOCAL / np.maximum(0.01, vec[:, :1]) + np.array(
            [WIDTH / 2, HEIGHT / 2]
        )
        ok = (vec[:, 0] > 0.02) & (np.sum(rot.apply(self.normals) * vec, axis=1) > 0)
        ok &= ((uv >= 8) & (uv < [WIDTH - 8, HEIGHT - 8])).all(1)
        self.d.qpos[:] = pose
        mj.mj_fwdPosition(self.m, self.d)
        for j in range(2):
            if ok[j]:
                dist = mj.mj_ray(
                    self.m,
                    self.d,
                    points[j],
                    vec[j] / lens[j],
                    GROUPS,
                    True,
                    self.exclude,
                    self.hit,
                )
                ok[j] = dist < 0 or dist > lens[j]
        ok &= self.rng.random(2) >= 0.03
        uv += self.rng.normal(scale=1.0, size=(2, 2))
        obs = np.column_stack((uv * ok[:, None], ok))
        self.records.append(obs)
        return obs


class Brake:
    """The only feedback is past 2-D pixel positions and visibility bits."""

    def __init__(self):
        self.prev = None
        self.yaw = 0.0
        self.last_tick = None
        self.gains = []
        self.estimates = []

    def read(self, stamp, pixels):
        diff = pixels[1, :2] - pixels[0, :2]
        if np.all(pixels[:, 2]) and np.linalg.norm(diff) > 40:
            angle = np.arctan2(diff[1], diff[0])
            if self.prev is not None:
                self.yaw += (angle - self.prev + np.pi) % (2 * np.pi) - np.pi
            self.prev = angle
            self.last_tick = stamp
        self.estimates.append(self.yaw / (2 * np.pi))

    def gain(self, tick, count):
        k = 1.0
        if self.last_tick is None or tick - self.last_tick > 80:
            k = 1.0 if count < 10 else 0.0
        elif count >= 7:
            remain = 720.0 - np.degrees(self.yaw)
            # Approximate braking response at the end of a stroke. The passive
            # return to the posture alone loses about five degrees.
            if remain < 10:
                k = 0.0
            else:
                k = np.interp(
                    remain,
                    [10, 18, 28, 40, 51, 58, 64, 68],
                    [0.48, 0.56, 0.66, 0.76, 0.85, 0.91, 0.96, 1.0],
                )
        self.gains.append(float(k))
        return k
