"""Causal direction display and a paired-observer stopping rule. NumPy only."""

import numpy as np
from observer import LEADS, permission
from turn_sense import sigmoid, summarize


def current(y, lead=20):
    """Visible signals at time i only. No backward smoothing or label inputs.

    The time budget includes the forecast horizon. A recent loss of estimated
    support in either of the last two ticks vetoes the geometrical display.
    """
    valid = np.cumsum(y["valid"], axis=-1)
    count = valid.copy()
    count[..., 20:] -= valid[..., :-20]
    contact = y["flags"][..., 0]
    support = contact.copy()
    support[..., 1:] = np.minimum(contact[..., 1:], contact[..., :-1])
    widths = y["width"][..., LEADS.index(lead), :]
    return (
        (count >= 2)
        & (y["age"] + lead <= 260)
        & (support > 0.9)
        & (widths[..., 0] <= 15)
        & (widths[..., 1] <= 20)
    )


def signed_offset(y):
    """Do not issue a sign from an unseen pen, even at a large raw estimate."""
    value = y["properties"][..., 0]
    ok = current(y) & (abs(value) >= 6)
    return np.where(ok, np.sign(value), 0).astype(np.int8)


def logit(probability):
    x = np.clip(probability, 1e-5, 1 - 1e-5)
    return np.log(x / (1.0 - x))


def indicators(model, y, old, q, u):
    """Inputs are the summary of the two observers, never a physical target."""
    p = permission(model, y, q, u)
    r = summarize(old, y["valid"])
    data = []
    for record in (p, r):
        data.extend(
            [
                logit(record["motion_confidence"]),
                logit(record["low_confidence"]),
                logit(record["min_clear"]),
                logit(record["worst_contact"]),
                logit(record["worst_pressure"]),
                np.clip(record["min_radius"], 0.0, 0.20),
                np.clip(record["brake_drift_deg"], 0, 20),
            ]
        )
    data.extend(
        [
            p["readable"],
            np.abs(p["min_radius"] - r["min_radius"]),
            np.clip(np.abs(p["predicted_turns"] - r["predicted_turns"]), 0, 0.1),
        ]
    )
    return np.stack(data, axis=-1), p["eligible"]


def probability(coefficients, data):
    z = (data - coefficients["mean"]) / coefficients["scale"]
    return sigmoid(coefficients["intercept"] + z.clip(-4, 4) @ coefficients["weight"])


def approve(coefficients, model, y, old, q, u):
    data, eligible = indicators(model, y, old, q, u)
    return eligible & (probability(coefficients, data) >= coefficients["threshold"])
