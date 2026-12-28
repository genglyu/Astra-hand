"""Two contact-triggered residuals for the low-level 1 kHz finger controller.

Weights, geometry and this file can be used without the physics engine.
No input carries mass, material, a success label or a contact partner.
"""

import numpy as np
from hand_reflex import encode, predict

GATES = (335, 425)
SPAN = (85, 98)
FORCE = 0.72


def sense(net, which, angles, close, history, bits, previous):
    effort = np.full_like(angles, FORCE, dtype=float)
    t = np.full_like(angles, GATES[which], dtype=float)
    x = encode(t, angles, effort, close, history, bits)
    contact = 2 * predict(net, x) - 1.0
    # The actor uses angles and inferred/optional contact, without late outcomes.
    return np.concatenate(
        [((x - net["mean"]) * net["inv"]).clip(-4, 4), contact, previous], -1
    )


def feature(net, i, g, history, switches, previous):
    bits = -np.ones(3) if switches is None else np.asarray(switches, dtype=float)
    return sense(net, i, g.yaw, g.close, history, bits, previous)


def policy(net, i, x):
    key = "stage" + str(i)
    z = x
    for j in range(3):
        z = z @ net[key + "_w" + str(j)] + net[key + "_b" + str(j)]
        if j < 2:
            z = np.tanh(z)
    return np.tanh(z)


def correction(action, basis):
    return np.einsum("...i,...ij->...j", action, basis)


def blend(t, i):
    a = np.clip((t - GATES[i]) / SPAN[i], 0.0, 1.0)
    return a * a * (3 - 2 * a)
