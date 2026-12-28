"""NumPy-only streaming readout for an already placed fixed-wrist pen.

Inputs are camera pixels, sampled encoder angles and nominal joint requests.
Calling finish returns local evidence, never a motor instruction or a waiver
of upstream checks. The dual decision may be disabled when the driving actor
does not expose its own sensor-derived belief.
"""

import hashlib
from pathlib import Path

import numpy as np
from calibrated import PARAMETERS, RGBTracker, calibrated_model
from confidence import approve, current, signed_offset
from observer import STEP, STEPS, accepted
from partial import infer
from spin_camera import observe, read
from turn_sense import CAMERA, LAG, Horizon

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "models/turn_sense.npz"


def load(dual=False):
    model, params = calibrated_model()
    if not dual:
        return model, params, None, None
    with np.load(HERE / "confidence.npz") as z:
        coefficients = dict(z)
    for key, path in (("prior_sha256", PRIOR), ("calibration_sha256", PARAMETERS)):
        if str(coefficients[key]) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Stopping calibration is for different weights")
    with np.load(PRIOR) as z:
        prior = dict(z)
    return model, params, prior, coefficients


class Monitor:
    def __init__(self, assets, *, repeat=False, order=1):
        if order not in (-1, 1):
            raise ValueError("Expected fixed camera orientation from the handover")
        model, params, prior, self.coefficients = assets
        self.order = order
        self.sensor = RGBTracker(model, params, repeat)
        self.legacy = Horizon(prior, repeat) if prior is not None else None
        self.pending = None

    def update(self, t, q, previous_request, *, rgb=None, exposure=None, partial=False):
        """Update at a 20 ms tick. At t=0 previous_request is ignored.

        t and exposure are in ms, q and previous_request in rad. A photograph,
        if present, must be the actual t-20 exposure delivered on a 40 ms tick.
        order was fixed by the handover, independently of the hidden ballast.
        """
        if self.pending is not None:
            raise ValueError("Previous actor estimate is missing")
        if len(self.sensor.values) >= STEPS or t != len(self.sensor.values) * STEP:
            raise ValueError("Out-of-order clock")
        q = np.asarray(q)
        previous = q if t == 0 else np.asarray(previous_request)
        for x in (q, previous):
            if x.shape != (22,) or not np.isfinite(x).all():
                raise ValueError("Expected 22 finite joint readings")
        xy = hint = None
        if rgb is not None:
            if t % CAMERA or exposure != t - LAG:
                raise ValueError("Invalid exposure")
            v = read(rgb)[:: self.order]
            result = observe(v)
            if result is not None:
                candidate = accepted(result[1][[0, -1]].ravel()).reshape(2, 2)
                if np.isfinite(candidate).all():
                    xy = candidate
            if partial and xy is None and 40 <= t < 2640:
                p = self.sensor.values[(t - 40) // STEP]
                hint = infer(v, p["pose"][0], p["width"][0], p["age"] + 20)
        raw = self.sensor.update(t, q[13:], previous[13:], px=xy, exposure=exposure)
        if self.legacy is not None:
            self.pending = (
                t,
                q.copy(),
                previous.copy(),
                None if xy is None else xy.copy(),
            )
        tail = self.sensor.values[-20:]
        signals = {
            key: np.stack([x[key] for x in tail])
            for key in ("age", "flags", "width", "valid", "properties")
        }
        return {
            "observed": xy,
            "inferred": hint,
            "forecasts": {h: v for h, v in raw.items() if current(signals, h)[-1]},
            "offset_sign": int(signed_offset(signals)[-1]) or None,
            "age_ms": None if self.sensor.last < -LAG else int(t - self.sensor.last),
        }

    def after_action(self, t, estimate):
        """Optional second observer receives the actor's current 4-vector belief.

        The actor is responsible for its causal estimate. It must never supply
        measured ground truth or any future belief from later in the round.
        """
        if self.pending is None or self.pending[0] != t:
            raise ValueError("No corresponding sensor update")
        if np.shape(estimate) != (4,) or not np.isfinite(estimate).all():
            raise ValueError("Invalid estimate")
        self.legacy.predict(*self.pending, np.asarray(estimate))
        self.pending = None

    def finish(self):
        if self.pending is not None:
            raise ValueError("Missing final actor estimate")
        strict = bool(self.sensor.report()["approved"])
        if self.legacy is None:
            return {"rgb": strict}
        values = self.sensor.values
        y = {key: np.stack([v[key] for v in values]) for key in values[0]}
        dual = approve(
            self.coefficients,
            self.sensor.model,
            y,
            np.stack(self.legacy.live),
            np.stack(self.sensor.q),
            np.stack(self.sensor.u),
        )
        return {"rgb": strict, "fusion": bool(dual)}
