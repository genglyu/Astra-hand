"""Portable numerical controller and offline replay. All inputs in SI units.

No drivers or simulator. The output is a proposed position setpoint and,
in drive mode, the additive torque for the SAME torque-limited actuator.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from glove_inverse import HandTree
from glove_servo import GUARDED, Local

HERE = Path(__file__).resolve().parent


class Servo:
    def __init__(self, folder=HERE, mode="local"):
        with np.load(folder / "calibration.npz", allow_pickle=False) as src:
            data = dict(src)
        tab = {k: x for k, x in data.items() if not k.startswith("law_")}
        tab["law"] = {k[4:]: x for k, x in data.items() if k.startswith("law_")}
        self.hand = HandTree(data)
        self.control = Local(tab, mode, GUARDED, dt=0.002)

    def reset(self):
        self.control.reset()

    def tick(
        self,
        measurement,
        reference_when_sampled,
        desired,
        velocity,
        acceleration,
        *,
        age_s,
        blocked=None,
    ):
        if not 0.0 <= age_s < np.inf:
            raise ValueError("Nonnegative sample age in seconds required.")
        signals = (measurement, reference_when_sampled, desired, velocity, acceleration)
        if not all(x.shape == (22,) and np.isfinite(x).all() for x in signals):
            raise ValueError("Expected five finite vectors of 22 joint values.")
        if blocked is not None and (blocked.shape != (22,) or blocked.dtype != bool):
            raise ValueError("Invalid joint mask")
        dynamic = self.hand.torque(desired, velocity, acceleration)
        lead = self.control.reference(desired, velocity, dynamic)
        return self.control.update(
            measurement,
            reference_when_sampled,
            desired,
            lead,
            age_s=age_s,
            force_mask=blocked,
        )


def check(folder, repeat):
    info = json.loads((folder / "manifest.json").read_text())
    inputs = dict(np.load(folder / "inputs.npz", allow_pickle=False))
    ref = dict(np.load(folder / "reference.npz", allow_pickle=False))
    result = {"tests": {}}
    for name, opts in info["tests"].items():
        servo = Servo(folder, opts["mode"])
        n = opts["n"]
        u = np.empty((n, 22))
        ff = np.empty_like(u)
        times = np.empty((repeat, n))
        series = tuple(
            inputs[name + "_" + key]
            for key in ("enc", "reference", "target", "velocity", "acceleration")
        )
        age = opts["age_s"]
        for j in range(repeat):
            servo.reset()
            for i, args in enumerate(zip(*series, strict=True)):
                start = perf_counter_ns()
                command, feed = servo.tick(*args, age_s=age)
                times[j, i] = (perf_counter_ns() - start) / 1000.0
                u[i] = command
                ff[i] = feed
            errors = np.array(
                [
                    np.max(abs(u - ref[name + "_command"])),
                    np.max(abs(ff - ref[name + "_feed"])),
                ]
            )
            if not np.isfinite(errors).all() or errors.max() > 1.0e-9:
                raise AssertionError((name, errors))
        result["tests"][name] = {
            "samples": int(times.size),
            "max_abs_rad": float(errors[0]),
            "max_abs_Nm": float(errors[1]),
            "us_p50_p95_p99_max": np.round(
                np.quantile(times, [0.5, 0.95, 0.99, 1.0]), 2
            ).tolist(),
            "over_2ms": int((times > 2000.0).sum()),
        }
    result["calibration_bytes"] = (folder / "calibration.npz").stat().st_size
    result["numpy_only"] = not any(
        k in sys.modules for k in ("mujoco", "torch", "scipy")
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=HERE)
    p.add_argument("--repeat", type=int, default=3)
    o = p.parse_args()
    print(json.dumps(check(o.folder, o.repeat), indent=2))
