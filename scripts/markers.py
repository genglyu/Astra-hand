"""Rigid, purely visual attachments for the MuJoCo replay and camera."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def mark(scene, pose, kind, insert_mm=49, rgb_test=False, tags=False):
    center = pose[22:25]
    rot = Rotation.from_quat(pose[25:29], scalar_first=True)

    def add(a, r, color, b=None):
        g = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([r] * 3),
            center + rot.apply(a),
            np.eye(3).ravel(),
            np.array([*color, 1.0], dtype=np.float32),
        )
        if b is not None:
            mj.mjv_connector(
                g,
                mj.mjtGeom.mjGEOM_CYLINDER,
                r,
                center + rot.apply(a),
                center + rot.apply(b),
            )
        return g

    if kind == "weighted":
        if not rgb_test:
            for pos, length, tint in [
                (insert_mm * 0.001, 0.016, (1.0, 0.6, 0.062)),
                (insert_mm * 0.001 * 4 / 14, 0.003, (1.0, 1.0, 1.0)),
            ]:
                add([0, 0, pos - length / 2], 0.00604, tint, [0, 0, pos + length / 2])
        for sign, tint in [(-1, (0.014, 0.15, 0.99)), (1, (1.0, 0.83, 0.026))]:
            g = add([0, 0, sign * 0.059], 0.00606, tint, [0, 0, sign * 0.067])
            g.specular = 0.06
            g.shininess = 0.05
    if kind == "ball":
        for unit, radius, tint in [
            ([0, 0.6, 0.8], 0.010, (1.0, 0.28, 0.035)),
            ([0, -0.8, 0.6], 0.007, (0.97, 0.97, 0.96)),
        ]:
            v = np.array(unit)
            add(v * 0.031, radius, tint, v * 0.0341)
    if kind == "apple":
        add([0, 0, 0.025], 0.0016, (0.22, 0.06, 0.01), [0.003, -0.002, 0.043])
        add([0.003, -0.002, 0.038], 0.0034, (0.12, 0.48, 0.028), [0.021, -0.008, 0.04])

        if tags:
            from shape import MARKS, NORM

            for pos, normal, tint in zip(
                MARKS, NORM, [(0.0, 0.8, 0.94), (1.0, 0.8, 0.02)]
            ):
                add(pos - normal * 0.0007, 0.003, tint, pos + normal * 0.0006)


def prop_mark(scene, q, task, size=None):
    """Small visual fixtures for the interactive replay, separate from collision geometry."""

    def shape(kind, dim, tint, where, start=22):
        rot = Rotation.from_quat(q[start + 3 : start + 7], scalar_first=True)
        item = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(
            item,
            kind,
            np.array(dim),
            q[start : start + 3] + rot.apply(where),
            rot.as_matrix().ravel(),
            np.array([*tint, 1.0], np.float32),
        )

    if task in ("walk", "toss"):
        for sign, color in ((1, (0.96, 0.16, 0.02)), (-1, (0.025, 0.2, 0.8))):
            shape(
                mj.mjtGeom.mjGEOM_CYLINDER,
                (0.013, 0.00004, 0),
                color,
                (0, 0, 0.00147 * sign),
            )
            shape(
                mj.mjtGeom.mjGEOM_CYLINDER,
                (0.003, 0.00005, 0),
                (0.96, 0.7, 0.1),
                (0.006, 0, 0.00154 * sign),
            )
    if task in ("snap", "cards", "poker"):
        for i, num in enumerate((1, 7)):
            base = 22 + 7 * i
            w, h, t = size
            width, length = sorted([w, h])
            shape(
                mj.mjtGeom.mjGEOM_BOX,
                (w, h, 0.000003),
                (0.92, 0.91, 0.84),
                (0, 0, t + 0.000003),
                base,
            )
            shape(
                mj.mjtGeom.mjGEOM_BOX,
                (w, h, 0.000003),
                (0.04, 0.11, 0.29),
                (0, 0, -t - 0.000003),
                base,
            )
            for j in range(num):
                xy = (
                    [(0.0, 0.0)]
                    if num == 1
                    else [
                        (xx * width, yy * length)
                        for xx in [-0.47, 0.47]
                        for yy in [-0.6, 0.0, 0.6]
                    ]
                    + [(0.0, 0.3 * length)]
                )
                x, y = xy[j]
                if w > h:
                    x, y = y, -x
                tint = (0.86, 0.02, 0.06) if num == 1 else (0.018, 0.024, 0.05)
                shape(
                    mj.mjtGeom.mjGEOM_CYLINDER,
                    (width * (0.48 if num == 1 else 0.19), 0.000004, 0.0),
                    tint,
                    (x, y, t + 0.00001),
                    base,
                )
