"""Delay just one near-camera result. No physics labels or future observations."""

import numpy as np
from pen_balance import response
from pen_condition import Controller, frame
from pen_response import infer
from spin_camera import H, W, observe

EXPOSURE = 60
DELIVERY = 111
MODES = ("ontime", "late", "preview")


def confidence(points, pair):
    """Require the original 2-D fit and well-supported, mutually consistent rings."""
    if pair is None or not np.isfinite(pair).all():
        return False
    fit = observe(points)
    if fit is None:
        return False
    _, uv, residual, rings = fit
    return bool(
        np.array_equal(pair, uv[[0, -1]])
        and (len(rings) >= 5 or (0 in rings and 5 in rings))
        and residual <= 0.50
    )


def preview(first, second):
    """A single constant-velocity 40 ms step on two actual 2-D projections."""
    if first is None or second is None:
        return None, "missing"
    samples = np.array([first, second], dtype=float)
    if samples.shape != (2, 2, 2) or not np.isfinite(samples).all():
        return None, "missing"
    guess = samples[1] + (samples[1] - samples[0])
    sequence = np.vstack((samples, guess[None]))
    if np.any(sequence < 2) or np.any(sequence > [W - 2, H - 2]):
        return None, "edge"
    vectors = sequence[:, 1] - sequence[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    if min(lengths) < 120:
        return None, "short"
    axes = vectors / lengths[:, None]
    if (axes[:-1] * axes[1:]).sum(axis=1).min() < np.cos(0.10):
        return None, "orientation"
    if (abs(np.diff(lengths)) > 0.06 * lengths[:-1]).any():
        return None, "scale"
    if np.linalg.norm(samples[1] - samples[0], axis=1).max() > 8.0:
        return None, "jump"
    return guess, "used"


class PreviewController(Controller):
    """Change only coordinate inputs to the first load estimator. No fake image."""

    def __init__(self, net):
        super().__init__(net)
        self.trusted = []
        self.decision = "pending"
        self.guess = None

    def probe(self, images, e, *, extracted=False):
        if len(images) != 3 or images[2] is not None or self.d is not None:
            raise ValueError("Expected two timely measurements and one pending frame")
        if self.trusted != [True, True]:
            self.decision = "untrusted"
        else:
            self.guess, self.decision = preview(images[0], images[1])
        if self.guess is None:
            return super().probe(images, e, extracted=extracted)
        p = np.stack([frame(image, extracted) for image in images])
        x = response(p[None], np.asarray(e)[None])
        # pen_balance.response contains 3 x 4 positions, 2 x 4 differences and
        # then THREE REAL visibility bits. Do not grant visibility to our guess.
        assert x[0, 20:23].tolist() == [1, 1, 0]
        x[0, 8:12] = self.guess.ravel()
        x[0, 16:20] = (self.guess - p[1]).ravel()
        self.d = infer(self.net, "observe", x)
        return self.d[0].copy()


class CameraClock:
    """Schedule one delayed result, only on the first probe of a mission."""

    def __init__(self, ctrl, mode):
        if mode not in MODES or ctrl.mode:
            raise ValueError("Expected a first turn")
        self.mode = mode
        self.ctrl = ctrl
        self.pending = None
        self.arrivals = []
        self.visible = None
        self.preview = None
        if mode == "preview":
            self.preview = PreviewController(ctrl.agent.net)
            ctrl.agent = self.preview

    def receive(self, exposure, t, points, ends):
        if exposure == EXPOSURE and self.mode != "ontime":
            assert t == 80 and self.pending is None
            self.pending = ends
            return
        if exposure < 80:
            self.arrivals.append(t)
            if self.preview is not None:
                self.preview.trusted.append(confidence(points, ends))
        self.ctrl.image(exposure, t, ends)

    def before_update(self, t):
        if t == 80:
            self.visible = [
                bool(s in self.ctrl.frames and np.isfinite(self.ctrl.frames[s]).all())
                for s in (-20, 20, 60)
            ]
        if t == DELIVERY and self.mode != "ontime":
            assert self.pending is not None and EXPOSURE not in self.ctrl.frames
            self.ctrl.image(EXPOSURE, t, self.pending)
            self.arrivals.append(t)
            self.pending = None

    def info(self):
        assert self.pending is None
        return {
            "mode": self.mode,
            "arrivals": self.arrivals,
            "visible_at_80": self.visible,
            "decision": self.preview.decision if self.preview else "disabled",
            "predicted_px": self.preview.guess.tolist()
            if self.preview and self.preview.guess is not None
            else None,
        }
