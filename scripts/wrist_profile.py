"""Calibrated camera and prop geometry in the Wave palm frame, in millimetres.
This module has no simulation or robot dependencies.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def euler(axis, value):
    return Rotation.from_euler(axis, [value], degrees=True).as_matrix().squeeze()


SIZE = (640, 400)
FOV = 58.0
UV = np.array(SIZE) / 2
F = UV[1] / np.tan(np.radians(FOV / 2))
P = np.r_[47.0, -24.0, -7.0]
LOW = np.r_[30.0, -24.0, -7.0]
R = euler("x", -23.0) @ np.diag([-1.0, -1.0, 1.0])

PALM_UP = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
DISK = np.r_[81.79262320344861, 32.795697759134285, 115.1435156029872]
LINE = np.r_[-0.42735638814225074, -0.5095681814869081, 0.7467976874161673]

DIAMETER = 28.0
THICKNESS = 2.1
CHAMFER = 0.48


def orient(pitch, yaw, roll):
    return euler("z", yaw) @ PALM_UP @ euler("y", pitch) @ euler("z", -roll)


def disk(angle=9.0):
    up = orient(25.0, 22.0, 20.0)[2]
    y = np.cross(up, LINE)
    y /= np.linalg.norm(y)
    return np.c_[LINE, y, np.cross(LINE, y)] @ euler("x", angle)
