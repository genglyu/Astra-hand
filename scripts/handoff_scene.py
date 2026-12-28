"""Environment and perturbations for a stationary-donor handoff benchmark.

The right hand is an independently prescribed donor. Its arm and grasp
may wander *after* the left hand starts moving. No target is sent to the
receiver. The coin is free throughout, including the settling interval.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from dual_trial import NQ, SIDES, model
from magic_drop_plan import EDGE, LINE, change
from pass_plan import frames, plan, retract
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from t800_dual import AL, AR, LH, RH
from t800_model import build
from wrist_profile import disk
from wrist_sensor import CAM, LEFT_CAM, Reader

LEAD = 800
END = 4600 + LEAD
CONDITIONS = ("pose", "mixed", "stress")


def case(seed, domain, index):
    """Conditions are indexed independently. No draw is rejected or replaced."""
    tier = CONDITIONS.index(domain)
    rng = np.random.default_rng([seed, tier, index])

    def pick(*ranges):
        return float(rng.uniform(*ranges[tier]))

    def vector(n, *ranges):
        v = rng.normal(size=n)
        return (v * (pick(*ranges) / np.linalg.norm(v))).tolist()

    zero = (0, 0)
    return {
        "group": domain,
        "index": index,
        "seed": seed,
        "left_arm": vector(7, (0.03, 0.10), (0.035, 0.13), (0.09, 0.18)),
        "donor_arm": vector(7, (0.025, 0.075), (0.04, 0.115), (0.09, 0.17)),
        "donor_late": vector(7, zero, (0.003, 0.009), (0.008, 0.016)),
        "shift_mm": vector(3, zero, (0.65, 1.85), (1.65, 3.2)),
        "angle": pick((8, 10), (6, 12), (3, 15)),
        "preload": pick((0.38, 0.38), (0.32, 0.44), (0.28, 0.5)),
        "mass": pick((0.0075, 0.0075), (0.006, 0.009), (0.0055, 0.0105)),
        "mu": pick((0.75, 0.75), (0.46, 0.85), (0.31, 0.67)),
        "bevel": pick((0.48, 0.48), (0.4, 0.56), (0.36, 0.60)),
        "friction_ratio": pick((1, 1), (0.97, 1.03), (0.88, 1.12)),
        "gain_ratio": pick((1, 1), (0.98, 1.02), (0.92, 1.08)),
        "encoder": [
            vector(7, zero, (0.0001, 0.00035), (0.0004, 0.0013)) for _ in SIDES
        ],
        "finger_zero": [
            vector(9, zero, (0.0002, 0.0008), (0.001, 0.003)) for _ in SIDES
        ],
        "optical_mm": [vector(3, zero, (0.04, 0.12), (0.20, 0.55)) for _ in SIDES],
        "optical_deg": [vector(3, zero, (0.018, 0.055), (0.08, 0.25)) for _ in SIDES],
        "noise": pick(zero, (1.0, 3.0), (4.0, 7.0)),
        "blur": pick(zero, (0.0, 0.4), (0.6, 1.1)),
        "sensor_seed": int(rng.integers(2**31)),
        # Deliberately off-center at the first physics step. Shift in the
        # plane normal to the pinch line. Tangency is not required.
        "rim_shift_mm": float(rng.choice((-1, 1)))
        * pick(zero, (0.30, 1.55), (1.20, 2.50)),
        "normal_shift_mm": pick(zero, (-0.45, 0.45), (-0.90, 0.90)),
        "opening_mm": pick(zero, (0.07, 0.32), (0.30, 0.80)),
    }


def plant(z, visual=False, dt=0.00025):
    m = model(visual, dt=dt, mu=z["mu"], mass=z["mass"], bevel=z["bevel"])
    # Unknown servo gains and Coulomb friction in both hands. The
    # controller computes its feedforward with the unperturbed model.
    m.dof_frictionloss[np.r_[LH, RH]] *= z["friction_ratio"]
    m.actuator_gainprm[:44, 0] *= z["gain_ratio"]
    m.actuator_biasprm[:44, 1] *= z["gain_ratio"]
    m.actuator_biasprm[:44, 2] *= np.sqrt(z["gain_ratio"])
    return optical_adjustment(m, z)


def optical_adjustment(m, z):
    for j, name in enumerate((CAM, LEFT_CAM)):
        cam = m.camera(name)
        offset = Rotation.from_rotvec(np.deg2rad(z["optical_deg"][j]))
        base = Rotation.from_quat(cam.quat, scalar_first=True)
        cam.pos[:] += np.array(z["optical_mm"][j]) * 0.001
        cam.quat[:] = (base * offset).as_quat(scalar_first=True)
    return m


def finger_move(m, d, distance, opening=0.0):
    # Perturb the donor's pinch by moving the two requested pad locations.
    # Do not prescribe the eventual position or rotation of the coin.
    palm = d.body("right_hand_C_MC").xmat.reshape(3, 3)
    J = np.zeros((3, m.nv))
    rows = []
    for i, name in enumerate(("thumb", "index")):
        b = d.body("right_" + name + "_DP")
        point = b.xpos + b.xmat.reshape(3, 3) @ EDGE[i] * 0.001
        mj.mj_jac(m, d, J, None, point, b.id)
        rows.append(J[:, RH[:9]] * 1000)
    jac = np.vstack(rows)
    scale = np.array([0.9, 0.55, 0.85, 0.58, 0.30, 1.0, 0.7, 0.72, 0.15])
    return np.linalg.lstsq(
        np.vstack([jac, 6 * np.diag(1 / scale)]),
        np.r_[
            palm @ (distance - LINE * opening / 2),
            palm @ (distance + LINE * opening / 2),
            np.zeros(9),
        ],
        rcond=None,
    )[0]


@lru_cache(maxsize=2)
def nominal(dt):
    return model(dt=dt)


def start(z, dt=0.00025, *, clearance=170):
    # Build the nominal hand commands before imposing any plant variations.
    base = nominal(dt)
    d0, p, u = plan(base, angle=z["angle"], preload=z["preload"], balanced=True)
    m = plant(z, dt=dt)
    d = mj.MjData(m)
    d.qpos[:] = d0.qpos
    if clearance != 90:
        left, right = frames(base)
        d.qpos[AL] = retract(base, "left", left, right @ disk()[:, 2], clearance)
    d.qpos[AL] += z["left_arm"]
    d.qpos[AR] += z["donor_arm"]
    # Keep the prepared pinch local to the randomized donor at reset.
    mj.mj_kinematics(base, d0)
    mj.mj_kinematics(m, d)
    b0 = d0.body("right_hand_C_MC")
    b = d.body("right_hand_C_MC")
    rot = b.xmat.reshape(3, 3) @ b0.xmat.reshape(3, 3).T
    d.qpos[NQ : NQ + 3] = b.xpos + rot @ (d0.qpos[NQ : NQ + 3] - b0.xpos)
    d.qpos[NQ + 3 :] = (
        Rotation.from_matrix(rot)
        * Rotation.from_quat(d0.qpos[NQ + 3 :], scalar_first=True)
    ).as_quat(scalar_first=True)
    A = Rotation.from_quat(d.qpos[NQ + 3 :], scalar_first=True).as_matrix()
    d.qpos[NQ : NQ + 3] += (
        A @ np.r_[0.0, z["rim_shift_mm"], z["normal_shift_mm"]] * 0.001
    )
    mj.mj_forward(m, d)
    d.qpos[RH[:9]] += finger_move(m, d, np.zeros(3), z["opening_mm"])
    mj.mj_forward(m, d)
    times = np.arange(END + 1)
    goals = np.vstack([np.tile(p[0, 0], (LEAD, 1)), p[0]])
    # The donor has a separate plan. Only the received encoder snapshots
    # of its actual motion are visible to the grasp planner.
    goals[:, AR] += np.array(z["donor_arm"]) + change(
        times, 820, 1260, np.zeros(7), np.array(z["donor_late"])
    )
    goals[:, AL] = d.qpos[AL]
    n = round(0.001 / dt)
    fingers = np.vstack([np.tile(u[0], (LEAD * n, 1)), u])
    adjust = finger_move(m, d, np.array(z["shift_mm"]))
    clocks = times[:-1:2]
    offset = change(clocks, 25, 310, np.zeros(9), adjust) + change(
        clocks, 2690, 2990, adjust, np.zeros(9)
    )
    fingers[:, :9] += offset.repeat(n * 2, axis=0)
    return m, d, goals, fingers, p[0, -1, AL].copy()


class Measurements:
    def __init__(self, z, dt):
        self.z = z
        self.dt = dt
        self.viewer = None
        self.bias = np.zeros(NQ)
        for i, (a, h) in enumerate(((AR, RH), (AL, LH))):
            self.bias[a] = z["encoder"][i]
            self.bias[h[:9]] = z["finger_zero"][i]

    def read(self, q, now, cameras=()):
        enc = q[:NQ] + self.bias
        images = {}
        for side in cameras:
            if self.viewer is None:
                self.viewer = Reader(plant(self.z, True, self.dt))
            k = SIDES.index(side)
            images[side] = self.shoot(self.viewer, q, k, now)
        return enc, images

    def shoot(self, viewer, q, k, now):
        viewer.camera = (CAM, LEFT_CAM)[k]
        img = viewer.read(q)
        if self.z["blur"] > 0.15:
            img = gaussian_filter(img, sigma=(self.z["blur"], self.z["blur"], 0))
        if self.z["noise"]:
            rng = np.random.default_rng([self.z["sensor_seed"], now, k])
            img = (
                (
                    img.astype(np.float32)
                    + rng.standard_normal(img.shape, dtype=np.float32) * self.z["noise"]
                )
                .clip(0, 255)
                .astype(np.uint8)
            )
        return img

    def empty(self, encoder_poses):
        """Separate calibration session, with neither hand holding a prop.

        Compare fixed measured poses with unobserved joint zero offsets.
        These four static exposures do not reset the manipulation trial.
        """
        booth = Reader(optical_adjustment(build(visual=True, wrists=True), self.z))
        try:
            photos = {}
            for k, side in enumerate(SIDES):
                photos[side] = []
                for i, reading in enumerate(encoder_poses):
                    image = self.shoot(booth, reading - self.bias, k, 10000 + i)
                    if booth.d.ncon:
                        raise ValueError("Calibration pose collision")
                    photos[side].append(image)
            return photos
        finally:
            booth.close()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
