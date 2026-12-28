"""Optional RGB post-calibration for the NumPy tracker, no training imports."""

import hashlib
import json
from pathlib import Path

import numpy as np
from observer import Tracker

HERE = Path(__file__).resolve().parent
PARAMETERS = HERE / "rgb_calibration.json"
WEIGHTS = HERE / "horizons.npz"


def bucket(age):
    # At the 20 ms clock the last reliable exposure may be arbitrarily old.
    return np.searchsorted([40, 120], age, side="left")


def gain(parameters, t, age):
    # Stage is known from the controller's clock, independent of actual motion.
    return np.asarray(parameters["gain"])[np.asarray(t >= 2640, int), bucket(age)]


def calibrated_model():
    parameters = json.loads(PARAMETERS.read_text())
    if (
        hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        != parameters["observer_sha256"]
    ):
        raise ValueError("RGB calibration belongs to different observer weights")
    with np.load(WEIGHTS) as z:
        model = dict(z)
    model["accept"] = parameters["threshold"]
    return model, parameters


class RGBTracker(Tracker):
    """Same sensor-only inputs, with empirical widths for rendered RGB."""

    def __init__(self, model, parameters, repeat=False):
        super().__init__(model, repeat)
        self.parameters = parameters

    def update(self, t, *args, **kwargs):
        result = super().update(t, *args, **kwargs)
        item = self.values[-1]
        correction = gain(self.parameters, t, item["age"])
        item["width"] *= correction
        return {
            h: (pose, item["width"][i].copy())
            for i, (h, (pose, _)) in enumerate(result.items())
        }
