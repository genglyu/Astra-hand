"""Optional load estimate when fewer than two probe exposures are usable.

Inference needs only the three timely endpoint measurements and 11 samples
of angle feedback. No task outcome, pose, case id, side or sign is available.
"""

import numpy as np
from pen_balance import JOINTS
from pen_condition import Controller, frame
from pen_response import pre

RAMP = np.linspace(-1.0, 1.0, 11)
KEYS = ("load_mu", "load_scale", "load_weight", "load_bias")


def features(e):
    if e.ndim != 3 or e.shape[1:] != (11, 22) or not np.isfinite(e).all():
        raise ValueError("Expected eleven 22-angle probe samples")
    q = e[:, :, JOINTS]
    return np.column_stack([q.mean(1), (q * RAMP[None, :, None]).mean(1)])


def linear(net, e):
    x = features(e)
    norm = np.clip((x - net["load_mu"]) / net["load_scale"], -4.0, 4.0)
    return np.clip(norm @ net["load_weight"] + net["load_bias"], -15.5, 15.5)


def agree(raw, load):
    return np.where(raw * load > 0.0, np.clip((raw + load) / 2, -15.5, 15.5), 0.0)


class LoadController(Controller):
    """Only fill an unobservable signed offset. Leave visible probes untouched."""

    def probe(self, images, e, *, extracted=False):
        original = super().probe(images, e, extracted=extracted)
        p = np.stack([frame(im, extracted) for im in images])
        if np.isfinite(p).all((1, 2)).sum() >= 2:
            return original
        e = np.asarray(e, dtype=float)
        raw = pre(self.net, p[None], e[None])[:, 1]
        load = linear(self.net, e[None])
        self.d[0, 1] = agree(raw, load)[0]
        return self.d[0].copy()
