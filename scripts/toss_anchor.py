"""Optional image-referenced corrective abduction. NumPy only, prior image from this hand."""

import numpy as np
from pen_policy import run_net
from toss_policy import FINGERS, READY


def vector(net, reference, now, q):
    ref = reference.reshape(len(q), -1)
    p = now.reshape(len(q), -1)
    ok = np.isfinite(p).all(1) & np.isfinite(ref).all(1)
    diff = np.where(ok[:, None], np.clip((ref - p) / 4.0, -3.0, 3.0), 0.0)
    offset = np.where(ok[:, None], np.clip((p - net["center"]) / 12.0, -2.0, 2.0), 0.0)
    fingers = (q - READY)[:, np.r_[FINGERS, FINGERS + 1, FINGERS + 2]]
    return np.column_stack(
        [diff, 0.25 * offset, np.clip(fingers * 18, -1.0, 1.0) * 0.25, 0.4 * (ok - 1.0)]
    )


def shift(net, reference, now, q):
    return run_net(net, "anchor", vector(net, reference, now, q))


def compensate(net, cmd, correction, phase):
    key = phase + "_lateral"
    basis = net[key]
    extra = correction @ basis.reshape(len(basis), -1)
    return np.clip(cmd + extra.reshape(cmd.shape), net["min_u"], net["max_u"])
