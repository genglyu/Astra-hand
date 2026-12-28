"""Find separated pad surfaces around a pair held at the lower left corner."""

import numpy as np
from scipy.optimize import least_squares
from snap import PADS, REST, contacts, explicit, mj, model, pose, rotation, verts
from spin import HIGH, LOW


class Pads:
    def __init__(self, m):
        self.m = m
        self.d = mj.MjData(m)
        self.body = m.geom_bodyid[np.array(PADS)]
        self.patches = []
        for j in PADS:
            from scipy.spatial.transform import Rotation

            rot = Rotation.from_quat(m.geom_quat[j], scalar_first=True)
            self.patches.append(rot.apply(verts(m, j)) + m.geom_pos[j] * 1000)

    def skin(self, hand):
        self.d.qpos[:22] = hand
        mj.mj_kinematics(self.m, self.d)
        base = self.d.xpos[self.body] * 1000
        axes = self.d.xmat[self.body].reshape(3, 3, 3)
        points = [v @ r.T + p for v, r, p in zip(self.patches, axes, base)]
        return points, axes

    def grasp(
        self,
        theta=0.72,
        roll=0.0,
        yaw=0.0,
        th=1.0,
        x=6.0,
        mid=5.0,
        iy=19.0,
        ty=9.0,
        ix=0.0,
        tx=0.0,
        rest=None,
    ):
        if rest is None:
            rest = REST
        hand = rest.copy()
        R = rotation(theta, roll, yaw)
        target = np.array(
            [[tx, ty, -th - 0.1], [ix, iy, th + 0.1], [0.0, 0.0, th + 0.1]]
        )

        def feature(j):
            hand[:13] = j
            pts, r = self.skin(hand)
            xyz = []
            for k, v in enumerate(pts):
                s = v @ R
                h = s[:, 2] * (1.0 if k == 0 else -1.0)
                w = np.exp((h - h.max()) / 0.65)
                point = w @ s / w.sum()
                point[2] = s[h.argmax(), 2]
                xyz.append(point)
            p = np.array(xyz) - target
            return p, r

        def cost(j):
            p, r = feature(j)
            longitudinal = np.einsum("ijk,j->ik", r.transpose(0, 2, 1), R[:, 2])
            return np.r_[
                ((p[1:] - p[0]) / [1.0, 1.0, 0.058]).ravel(),
                0.37 * (j - rest[:13]) / 0.31,
                0.84
                * (
                    longitudinal
                    - np.array([[0.35, 0.93, 0], [-0.35, -0.93, 0], [-0.35, -0.93, 0]])
                ).ravel(),
            ]

        r = least_squares(
            cost,
            np.clip(hand[:13], LOW[:13], HIGH[:13]),
            bounds=(LOW[:13], HIGH[:13]),
            max_nfev=90,
        )
        p, _axes = feature(r.x)
        corner = R @ (p.mean(0) - np.array([x, mid, 0.0]))
        return hand, R, corner, np.linalg.norm(r.fun)


if __name__ == "__main__":
    m = model()
    pads = Pads(m)
    for t in [0.35, 0.52, 0.63, 0.72, 0.86, 1.0, 1.2]:
        u, R, c, res = pads.grasp(t)
        d = explicit(m, pose(u, R, c, (63, 88, 1.0)))
        print(t, round(res, 2), u[:13].round(2), c.round(1), contacts(m, d))
        print(
            "relative", np.round((d.geom_xpos[[40, 58, 76, 34, 35]] * 1e3 - c) @ R, 1)
        )


def preload(m, q, R, power=1.2):
    """Approximate balanced preload using the three tip Jacobians."""
    from snap import PADS

    d = explicit(m, q)
    j = np.zeros((3, m.nv))
    ctrl = q[:22].copy()
    for scale, geom in zip((2.0, -1.0, -1.0), PADS):
        mj.mj_jacGeom(m, d, j, None, geom)
        ctrl += power * scale * (R[:, 2] @ j[:, :22]) / m.actuator_gainprm[:, 0]
    return np.clip(ctrl, LOW, HIGH)
