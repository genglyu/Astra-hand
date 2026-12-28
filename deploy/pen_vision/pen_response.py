"""Object properties inferred from a probe and from the first revolution. NumPy only.

Parameters use g, mm, dimensionless sliding friction and transverse radius of
gyration in mm. Only the history of commanded targets, angles, and RGB marker
measurements can be supplied at run time.
"""

import numpy as np
from pen_balance import response
from pen_policy import FRAME_TIMES, TRACKED, run_net

FRAMES = FRAME_TIMES[FRAME_TIMES < 720]
SAMPLES = np.arange(0, 721, 20)
NAMES = ("mass_g", "offset_mm", "sliding", "radius_mm")
CENTER = np.array([14.0, 0.0, 0.7, 38.0])
SCALE = np.array([4.0, 12.0, 0.24, 5.0])


def vector(p, e, u):
    n = len(e)
    cam = p.reshape(n, len(FRAMES), 4)
    valid = np.isfinite(cam).all(2)
    q = e[:, :, TRACKED]
    target = u[:, np.maximum(0, SAMPLES // 2 - 1)][:, :, TRACKED]
    # Thin the absolute samples. Retain every motor tracking error.
    return np.column_stack(
        [
            cam.reshape(n, -1),
            valid,
            q[:, ::3].reshape(n, -1),
            (target - q).reshape(n, -1),
            target[:, ::4].reshape(n, -1),
        ]
    )


def infer(net, name, x):
    h = np.nan_to_num((x - net[name + "_mean"]) / net[name + "_scale"])
    y = run_net(net, name, np.clip(h, -5.0, 5.0)) * SCALE + CENTER
    if name == "refit":
        y[:, 1] += x[:, -3]
    return np.clip(y, [6.0, -18.0, 0.22, 22.0], [25.0, 18.0, 1.18, 54.0])


def pre(net, p, e):
    return infer(net, "observe", response(p, e))


def update(net, p, e, u, prior):
    h = np.column_stack([vector(p, e, u), prior])
    return infer(net, "refit", h)
