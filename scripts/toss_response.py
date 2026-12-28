"""Read the signed balance of a low-toss pen from causal measurements only."""

import numpy as np
from toss_id import predict
from toss_policy import FINGERS, READY

SCHEMES = {
    "initial": (1, 1),
    "air": (3, 2),
    "landing": (5, 3),
    "after": (7, 4),
    "vision": (7, 0),
    "encoders": (0, 4),
}


def features(mode, pixel, q):
    n = len(q)
    t, k = SCHEMES[mode]
    out = []
    if t:
        p = pixel[:, :t].reshape(n, t, 4)
        good = np.isfinite(p).all(2)
        out.extend([p.reshape(n, -1), good])
        if t > 1:
            out.extend(
                [
                    (p[:, 1:] - p[:, :1]).reshape(n, -1),
                    np.diff(p, axis=1).reshape(n, -1),
                ]
            )
    if k:
        joints = np.r_[FINGERS, FINGERS + 1, FINGERS + 2, FINGERS + 3]
        a = (q[:, :k] - READY)[:, :, joints]
        out.append(a.reshape(n, -1))
        if k > 1:
            out.append(np.diff(a, axis=1).reshape(n, -1))
    return np.column_stack(out)


def estimate(net, mode, pixels, angles):
    m, n = SCHEMES[mode]
    if len(pixels) < m or len(angles) < n:
        raise ValueError("Not all measurements are available yet")
    x = features(mode, np.asarray(pixels)[None], np.asarray(angles)[None])
    return float(predict(net, mode, x)[0])
