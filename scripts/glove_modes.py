"""Small-signal check of the delayed outer position loop in a sliding joint.

The approximation freezes all other joints and drops incremental Coulomb
friction and elastic stiffness. It keeps the independent damper. Ignore
deadband, saturation, contact and coupling. A diagnostic, not a proof.
"""

from dataclasses import replace
from functools import lru_cache

import mujoco as mj
import numpy as np
from glove_accuracy import calibration, pose, reference_model, simulate
from glove_hysteresis import Spiral
from glove_hysteresis import nominal as law
from glove_isolation import OUT
from glove_model import write_json
from glove_precision import protocol, reduce
from glove_servo import BALANCED, CAPPED, PREDICT, Local
from glove_torsion import ASSISTED, D


@lru_cache(maxsize=1)
def properties():
    tab = calibration(True, True)
    m, _ = reference_model(True)
    d = mj.MjData(m)
    d.qpos[:] = pose(True, True)[0]
    mj.mj_forward(m, d)
    M = np.empty((22, 22))
    mj.mj_fullM(m, d, M)
    drag = np.zeros(22)
    drag[ASSISTED] = D
    return tab, np.diag(M).copy(), m.dof_damping.copy(), drag


def response(
    axis,
    gains,
    *,
    feedback_ms=18,
    command_ms=12,
    p=0.94,
    d=0.85,
    passive=0.75,
    grid=None,
):
    """Return frequency and open-loop response with positive DC feedback gain."""
    tab, inertias, friction, drag = properties()
    step = 0.001
    period = 2 * step
    ctl = Local({**tab, "law": law("memory", 1.0)}, "drive", gains, dt=period)
    # Two 1 ms velocity-implicit steps with a held extra torque. The
    # requested feed uses the calibrated gain. The stiffness in the plant
    # is the actual gain. The passive callback uses the previous velocity.
    nominal = tab["kp"][axis]
    kp = nominal * p
    kv = tab["kd"][axis] * d + friction[axis]
    inertia = inertias[axis]
    denom = inertia + step * kv
    v = (inertia - step * drag[axis] * passive) / denom
    k = kp * step / denom
    A = np.array([[1.0 - k * step, step * v], [-k, v]])
    B = np.array([step, 1.0]) * nominal * step / denom
    b = (A + np.eye(2)) @ B
    a = A @ A
    if grid is None:
        grid = np.geomspace(0.1, 125.0, 2000)
    w = 2 * np.pi * grid
    z = np.exp(1j * w * period)
    plant = ((z - a[1, 1]) * b[0] + a[0, 1] * b[1]) / (
        (z - a[0, 0]) * (z - a[1, 1]) - a[0, 1] * a[1, 0]
    )
    age = (feedback_ms + 6) * 0.001
    scale = np.clip((0.052 - age) / 0.028, 0.0, 1.0)

    def filtered(lag):
        return lag / (1.0 - (1.0 - lag) / z)

    low = filtered(ctl.slow)
    forecast = 1.0
    if gains.project_trim:
        forecast += (
            (1.0 - filtered(1.0 - np.exp(-period / 0.040)))
            * min(0.040, age + gains.filter_s)
            / 0.040
        )
    prop = (
        gains.feedback
        + gains.derivative * (1.0 - 1.0 / z) / period
        + low * ctl.hold_kp[axis]
    )
    integral = gains.hold_trim * period * forecast / (1.0 - 1.0 / z)
    controller = filtered(ctl.alpha) * (scale * prop + scale**2 * integral)
    loop = plant * controller * np.exp(-1j * w * (feedback_ms + command_ms) * 0.001)
    return grid, loop


def crossing(*args, **kwargs):
    f, loop = response(*args, **kwargs)
    # Above this phase additional gain in the delayed loop can reinforce
    # the error. Interpolate the first -180 degree crossing in frequency.
    angle = np.unwrap(np.angle(loop))
    i = int(np.flatnonzero(angle <= -np.pi)[0])
    w = (-np.pi - angle[i - 1]) / (angle[i] - angle[i - 1])
    return {
        "hz": float(f[i - 1] + w * (f[i] - f[i - 1])),
        "gain": float(abs((1 - w) * loop[i - 1] + w * loop[i])),
    }


def main():
    dst = OUT / "modes"
    dst.mkdir(parents=True, exist_ok=True)
    # Exact replay of the unassisted index PIP which oscillated. No other
    # scene-specific conditions or poses are sent to the two controllers.
    c = replace(list(protocol(28, 936160224, "challenge"))[-1][1], estimate_ms=6)
    result = {}
    for name, g in [("project", PREDICT), ("capped", CAPPED), ("balanced", BALANCED)]:
        simulation, r = simulate(c, "drive", g, damper=1.0, spiral=Spiral())
        w = simulation["windows"][-1]
        model = crossing(
            7, g, feedback_ms=c.encoder_ms, command_ms=c.transmit_ms, p=c.torque, d=c.kd
        )
        scan = [
            dict(axis=j, encoder_ms=ms, **crossing(j, g, feedback_ms=ms))
            for j in range(22)
            for ms in range(8, 25)
        ]
        result[name] = {
            "trial": simulation,
            "score": reduce(simulation),
            "index_model": model,
            "sweep": scan,
            "worst": max(scan, key=lambda x: x["gain"]),
        }
        actual = np.rad2deg(r["q"][:-1, 7] - r["reference"][:-1, 7])
        np.savez_compressed(
            dst / (name + ".npz"), error_deg=actual, torque=r["torque"][:, 7]
        )
        print(name, model, result[name]["worst"], w["worst_tail_pp_deg"], w["peak_hz"])
    write_json(dst / "summary.json", result)


if __name__ == "__main__":
    main()
