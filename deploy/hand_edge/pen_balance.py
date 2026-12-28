"""Infer the signed axial offset before release using three exposures and 80 ms of encoders."""

import numpy as np
from pen_policy import run_net

SPAN = 80
EXPOSURES = np.array([-20, 20, 60])
READS = np.arange(0, 81, 8)
JOINTS = np.array([13, 14, 15, 16, 18, 19, 20, 21])


def response(rgb_points, encoders, mode="both"):
    """No contact flag, hidden physics, or external estimate."""
    p = rgb_points.reshape(len(encoders), 3, 4)
    ok = np.isfinite(p).all(2)
    q = encoders[:, :, JOINTS]
    # Differential features cancel static pixel and encoder biases.
    im = np.column_stack(
        [
            p.reshape(len(p), -1),
            np.diff(p, axis=1).reshape(len(p), -1),
            ok.astype(float),
        ]
    )
    joints = np.column_stack(
        [q.reshape(len(q), -1), np.diff(q, axis=1).reshape(len(q), -1)]
    )
    if mode == "pixels":
        return im
    if mode == "encoders":
        return joints
    assert mode == "both"
    return np.column_stack([im, joints])


def estimate(net, pixels, q, mode="both"):
    x = response(pixels, q, mode)
    h = np.nan_to_num((x - net[mode + "_center"]) / net[mode + "_scale"])
    return np.clip(12 * run_net(net, mode, np.clip(h, -5.0, 5.0))[:, 0], -17.8, 17.8)


def early(net, pixels, q):
    if np.isfinite(pixels).all((1, 2)).sum() < 2:
        return None
    return float(estimate(net, pixels[None], q[None])[0])
