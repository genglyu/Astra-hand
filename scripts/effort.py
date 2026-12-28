"""Motor-side mechanical proxies in SI units. No power electronics or battery model."""

import numpy as np
from fruit import FINGER_DOF, PERIOD, pre
from hand import DT

NAMES = ("travel_rad", "positive_work_j", "torque2_n2m2s", "group_cost")
WEIGHTS = np.array([0.4, 0.35, 0.10, 0.15])


def group_amplitude(u):
    """Total absolute command change per interior cycle for each digit (radians)."""
    first = len(pre) + PERIOD
    v = np.abs(np.diff(u[..., first - 1 : first + PERIOD, :], axis=-2)).sum(axis=-2)
    return np.stack([v[..., sl].sum(axis=-1) for sl in FINGER_DOF.values()], axis=-1)


def terms(dq, tau, u):
    """Delta q and torque refer to the same integration interval; positive work is per joint."""
    dims = (-1, -2)
    travel = np.abs(dq).sum(axis=dims)
    work = np.maximum(dq * tau, 0.0).sum(axis=dims)
    square = np.einsum("...ij,...ij->...", tau, tau) * DT
    group = group_amplitude(u)
    return np.stack(
        [travel, work, square, (group / (0.25 + group)).sum(axis=-1)], axis=-1
    )


def measured(data):
    u, q, tau = data["ctrl"], data["qpos"][:, :22], data["torque_nm"]
    dq = np.diff(q, axis=0)
    amounts = terms(dq, tau, u)
    result = dict(zip(NAMES, amounts.tolist()))
    result["travel_deg"] = float(np.rad2deg(amounts[0]))
    result["negative_work_j"] = float(np.minimum(dq * tau, 0.0).sum())
    result["peak_torque_nm"] = float(np.max(abs(tau)))
    result["fingers"] = {}
    amp = group_amplitude(u)
    for j, (name, sl) in enumerate(FINGER_DOF.items()):
        w = dq[:, sl] * tau[:, sl]
        result["fingers"][name] = {
            "travel_deg": float(np.rad2deg(np.abs(dq[:, sl]).sum())),
            "positive_work_j": float(np.maximum(w, 0.0).sum()),
            "negative_work_j": float(np.minimum(w, 0.0).sum()),
            "torque2_n2m2s": float((tau[:, sl] ** 2).sum() * DT),
            "periodic_command_rad": float(amp[j]),
            "command_span_rad": float(np.ptp(u[:, sl], axis=0).max()),
            "contact_ms": int((data["normal_n"][:, j + 1] > 0.01).sum()),
        }
    return result
