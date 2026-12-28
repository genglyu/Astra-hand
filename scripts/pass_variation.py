"""Randomized transfer geometry, generated before motion and hidden from the hand.

The arm follows a perturbed insertion plan; a free pen moves only by physical
contact. The hand sees the original release reference, images and encoders.
"""

from dataclasses import replace

import numpy as np
from pass_path import CENTER, NORMAL, Routes
from scipy.spatial.transform import Rotation

BOUNDS = np.array([4.0, 1.0, 1.5, 3.0, 2.0])
LATERAL = np.array([0.0, 1.0, 0.0])
BASIS = np.column_stack([NORMAL, LATERAL, np.cross(NORMAL, LATERAL)])


def perturbations(seed, data):
    for a, b in zip(data[::2], data[1::2], strict=True):
        if (a["sign"], b["sign"]) != (-1, 1) or a | {
            "sign": 1,
            "z": [a["z"][0], -a["z"][1], a["z"][2]],
        } != b:
            raise ValueError("Expected adjacent counterweight pairs")
    rng = np.random.default_rng(seed)
    return rng.uniform(-BOUNDS, BOUNDS, (len(data) // 2, 5)).tolist()


class VariedRoutes(Routes):
    def __init__(self, model, delta):
        d = np.asarray(delta)
        if d.shape != (5,) or not np.isfinite(d).all() or np.any(abs(d) > BOUNDS):
            raise ValueError("Invalid insertion perturbation")
        center = CENTER + 0.001 * (BASIS @ d[:3])
        axis = Rotation.from_euler("yz", d[3:], degrees=True).apply(NORMAL)
        super().__init__(model, center, axis)

    def get(self, g, off, side):
        route = super().get(g, off, side)
        # The shifted target is used only in arm IK. In particular, do not
        # improve the image gate by revealing the injected reference shift.
        return replace(route, center=CENTER, normal=NORMAL)
