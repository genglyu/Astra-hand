"""Calibrated RGB(D) views of a marked pen. Only the scene renderer receives qpos."""

from dataclasses import dataclass

import numpy as np

W, H = 480, 360
AIM = np.array([0.0, 0.020, 0.152])


@dataclass
class Lens:
    name: str
    pos: tuple
    focal: float

    @property
    def basis(self):
        v = np.array(self.pos) - AIM
        z = -v / np.linalg.norm(v)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z])

    def project(self, pts):
        ray = (pts - self.pos) @ self.basis.T
        return ray[..., :2] * self.focal / np.maximum(ray[..., 2, None], 0.005) + [
            W / 2,
            H / 2,
        ]

    def unit(self, uv):
        v = (uv - [W / 2, H / 2]) / self.focal
        u = np.concatenate([v, np.ones_like(v[..., :1])], axis=-1) @ self.basis
        return u / np.linalg.norm(u, axis=-1, keepdims=True)


RIG = (
    Lens("wrist_A", (0.12, 0.12, 0.05), 355.0),
    Lens("wrist_B", (-0.12, -0.11, 0.045), 390.0),
    Lens("head", (0.21, 0.340, 0.505), 955.0),
    Lens("side", (0.37, -0.28, 0.295), 940.0),
)
