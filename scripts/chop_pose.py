"""Save an unmodified head RGB frame and world-space camera and wrist poses."""

import argparse
import json

import mujoco as mj
import numpy as np
from chop_camera import Camera, project
from chop_mat_model import PaddedBench
from chop_model import OUT
from chop_wrist import NAME, radial
from PIL import Image
from scipy.spatial.transform import Rotation
from t800_model import PALM


def report(ms=17040, profile=NAME, render=True):
    with np.load(OUT / (profile + ".npz")) as z:
        q = z["qpos"][round(0.001 * ms / float(z["dt"]))]
        b = PaddedBench.replay(z)
        axes = z["B"]
    m = b.m
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    head = d.body("LINK_O2S_LEFT_RGB")
    Q = head.xmat.reshape(3, 3)
    z = Q[:, 2]
    y, x = Q[2, 1], Q[2, 0]
    center = q[72:75]
    v = center - head.xpos
    v /= np.linalg.norm(v)

    def shift(axis):
        uv = project(np.array([center, center + 0.04 * axis]), Q, head.xpos)
        s, t = uv[1] - uv[0]
        return float((np.rad2deg(np.arctan2(t, s)) + 90) % 180 - 90)

    info = {
        "frame_ms": ms,
        "robot_legs_waist_max_abs_deg": float(max(abs(np.rad2deg(q[:13])))),
        "neck_deg": {m.joint(j).name: float(np.rad2deg(q[j])) for j in range(56, 58)},
        "right_arm_deg": {
            m.joint(j).name: float(np.rad2deg(q[j])) for j in range(27, 34)
        },
        "palm_radial_up_deg": radial(m, q),
        "left_position_m": head.xpos.tolist(),
        "left_rotation_columns_right_down_forward": Q.tolist(),
        "left_azimuth_deg": float(np.rad2deg(np.arctan2(z[1], z[0]))),
        "left_depression_deg": float(-np.rad2deg(np.arcsin(z[2]))),
        "left_horizon_tilt_deg": float(np.rad2deg(np.arctan2(x, -y))),
        "target_offset_from_camera_axis_deg": float(
            np.rad2deg(np.arccos(np.clip(z @ v, -1.0, 1.0)))
        ),
        "block_uv": project(center, Q, head.xpos).tolist(),
        "table_axis_image_deg": [shift(a) for a in axes.T[:2]],
        "table_yaw_deg": float(np.rad2deg(np.arctan2(axes[1, 0], axes[0, 0]))),
        "head_R_zyx_deg": Rotation.from_matrix(
            d.body("LINK_HEAD_PITCH").xmat.reshape(3, 3)
        )
        .as_euler("ZYX", degrees=True)
        .tolist(),
        "palm_m": d.body(PALM).xpos.tolist(),
        "base_m": d.body("LINK_BASE").xpos.tolist(),
        "feet_z_m": float(np.min(d.geom_xpos[:, 2])),
    }
    if render:
        cam = Camera(b.visual())
        try:
            for side in ["left", "right"]:
                rgb, _, _ = cam.image(q, side)
                Image.fromarray(rgb).save(OUT / f"{profile}_{side}_{ms}.png")
        finally:
            cam.close()
        (OUT / f"{profile}_pose_{ms}.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ms", type=int, default=17040)
    p.add_argument("--profile", default=NAME)
    print(report(**vars(p.parse_args())), flush=True)
