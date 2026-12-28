"""Causal mass, axial offset and friction readout for a stationary hand.

Three inputs are derived strictly from available sensors. The actor estimate
immediately after the probe is held for the lifetime of this object. Its
revision at 720 ms is available only at and after the controller update.
The recurrent observer contributes a running mean of accepted estimates.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from calibrated import PARAMETERS
from confidence import current
from observer import STEP, STEPS, TIME
from turn_sense import REVISE

COEFFICIENTS = Path(__file__).with_name("properties.json")
ACTOR = Path(__file__).resolve().parents[2] / "models/desk_spin.npz"
FIELDS = ("mass_g", "offset_mm", "friction")
CLOCK = TIME * STEP
# The controller's first 240 ms bring the fingers into position.
ACTIVE = CLOCK >= 240
STAGE = np.stack(
    [(TIME >= REVISE).astype(int), *(np.full(STEPS, 2, int) for _ in range(2))]
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_weights():
    saved = json.loads(COEFFICIENTS.read_text())
    if saved["actor_sha256"] != digest(ACTOR) or saved["rgb_sha256"] != digest(
        PARAMETERS
    ):
        raise ValueError("Calibration and policy mismatch")
    weights = np.array(saved["weights"])
    if (
        weights.shape != (3, 3, 3)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError("Invalid property weights")
    if not np.allclose(weights.sum(-1), 1):
        raise ValueError("Weights must sum to one per output and stage")
    return weights


def evidence(y, d):
    """Batch replay of a fixed 3-round trial, independent of any true labels.

    The last axis enumerates initial actor, current actor and running observer.
    Each placement is self-contained and holds a single pen in the same hand.
    """
    n = len(d) // 3
    d = np.asarray(d).reshape(n, 3, 2, 4)
    # The revised estimate is used at t=720 ms, never from the start.
    actor = d[:, :, (TIME >= REVISE).astype(int), :3]
    initial = np.broadcast_to(actor[:, :1, :1], actor.shape)
    usable = current(y).reshape(n, 3, STEPS) & ACTIVE
    obs = y["properties"][..., [1, 0, 2]].reshape(n, 3, STEPS, 3)
    valid = usable.reshape(n, -1, 1)
    numerator = np.where(valid, obs.reshape(n, -1, 3), 0).cumsum(1, dtype=float)
    average = (numerator / np.maximum(1, valid.cumsum(1))).reshape(obs.shape)
    return np.stack((initial, actor, average), -1), usable


def combine(sources, weights):
    """No sign when sources disagree or imply a nearly balanced pen."""
    estimate = (sources * weights).sum(-1)
    offsets = sources[..., 1, :]
    confident = (np.abs(estimate[..., 1]) >= 6.0) & (
        np.all(offsets >= 2.0, axis=-1) | np.all(offsets <= -2.0, axis=-1)
    )
    return estimate, np.where(confident, np.sign(estimate[..., 1]), 0).astype(np.int8)


class PropertyMemory:
    """One placement only. Reset on release, change of pen or reorientation.

    Call once per 20 ms sensor tick after the existing actor runs, including
    inactive and missing ticks. A new Monitor is constructed each round.
    """

    def __init__(self):
        self.weights = load_weights()
        self.initial = None
        self.total = np.zeros(3)
        self.count = 0
        self.clock = 0

    def update(self, reader, t, actor_estimate):
        """Read the current Monitor and the actor's sensor-derived estimate."""
        slot = self.clock % STEPS
        if (
            self.clock >= 3 * STEPS
            or t != slot * STEP
            or len(reader.sensor.values) != slot + 1
            or bool(reader.sensor.repeat) != (self.clock >= STEPS)
        ):
            raise ValueError("Missing, repeated or out-of-order property tick")
        a = np.asarray(actor_estimate, dtype=float)
        if a.shape != (4,) or not np.isfinite(a).all():
            raise ValueError("Expected current actor estimate")
        if self.initial is None:
            self.initial = a[:3].copy()
        stage = STAGE[self.clock // STEPS, slot]
        self.clock += 1
        if not ACTIVE[slot]:
            return None
        tail = reader.sensor.values[-20:]
        signals = {
            key: np.stack([v[key] for v in tail])
            for key in ("valid", "age", "flags", "width")
        }
        if not current(signals)[-1]:
            return None
        self.total += tail[-1]["properties"][[1, 0, 2]]
        self.count += 1
        sources = np.stack([self.initial, a[:3], self.total / self.count], axis=-1)
        values, sign = combine(sources, self.weights[stage])
        return {
            "mass_g": float(values[0]),
            "offset_mm": float(values[1]) if sign else None,
            "friction": float(values[2]),
        }
