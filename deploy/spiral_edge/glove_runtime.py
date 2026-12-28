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
from glove_servo import (
    ADAPTIVE,
    BALANCED,
    CAPPED,
    GUARDED,
    RESTORE_MS,
    THUMB_LEAD_MS,
    Local,
    authority,
)

HERE = Path(__file__).resolve().parent


class Servo:
    def __init__(self, folder=HERE, mode="local", *, release=False, balanced=False):
        with np.load(folder / "calibration.npz", allow_pickle=False) as src:
            data = dict(src)
        tab = {k: x for k, x in data.items() if not k.startswith("law_")}
        tab["law"] = {k[4:]: x for k, x in data.items() if k.startswith("law_")}
        self.hand = HandTree(data)
        profile = str(tab.get("profile", "preload"))
        if profile not in ("preload", "spiral"):
            raise ValueError("Unknown fixed-wrist calibration")
        if profile == "spiral" and release:
            raise ValueError(
                "This package needs an external collision-aware release plan"
            )
        if balanced and profile != "spiral":
            raise ValueError("The damping correction requires spiral calibration")
        gains = (
            (BALANCED if balanced else CAPPED)
            if profile == "spiral"
            else (GUARDED if release else ADAPTIVE)
        )
        self.control = Local(tab, mode, gains, dt=0.002)
        self.endpoint = tab.get("open_" + mode) if release else None
        self.begin = None

    def reset(self):
        self.control.reset()
        if self.control.glove:
            self.control.glove.reset_memory()
        self.begin = None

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

    def reopen(
        self,
        measurement,
        *,
        elapsed_ms,
        encoder_ms=2,
        estimate_ms=2,
        soft=False,
        staged=False,
    ):
        """Re-energize from measured pose. Keep integral action off in contact."""
        if self.endpoint is None:
            raise ValueError("Build a release session with release=True.")
        if elapsed_ms != self.control.n * 2 or encoder_ms < 0 or estimate_ms < 0:
            raise ValueError("Expected contiguous 2-ms ticks and nonnegative delays.")
        if self.begin is None:
            if measurement.shape != (22,) or not np.isfinite(measurement).all():
                raise ValueError("Invalid encoder sample")
            self.begin = measurement.clip(self.control.lo, self.control.hi)
        span = self.endpoint - self.begin
        if staged and not soft:
            raise ValueError("Staged release requires a drive-local gain ramp")
        restore = RESTORE_MS if soft else 0
        wait = np.zeros(22)
        if staged:
            wait[5:] = THUMB_LEAD_MS

        def sample(ms):
            f = ((ms - restore - wait) / 1300.0).clip(0.0, 1.0)
            x = f * f * f * (10.0 + f * (6.0 * f - 15.0))
            rate = 1.0 / 1.3
            v = 30.0 * f * f * (1.0 - f) ** 2 * rate
            a = 60.0 * f * (1.0 - f) * (1.0 - 2.0 * f) * rate * rate
            return self.begin + x * span, v * span, a * span

        past = sample(elapsed_ms - encoder_ms)[0]
        goal = sample(elapsed_ms + estimate_ms + 1)
        blocked = (abs(measurement - past) > np.deg2rad(3.5)) | (
            elapsed_ms < (restore if soft else 350)
        )
        return self.tick(
            measurement,
            past,
            *goal,
            age_s=0.001 * (encoder_ms + estimate_ms),
            blocked=blocked,
        )

    @staticmethod
    def gain_scale(elapsed_ms):
        """At the drive's application time. Scale position gain, damping and feedforward."""
        factor = authority(elapsed_ms)
        return factor, np.sqrt(factor), factor


def check(folder, repeat):
    if repeat < 1:
        raise ValueError("A replay needs at least one pass")
    info = json.loads((folder / "manifest.json").read_text())
    inputs = dict(np.load(folder / "inputs.npz", allow_pickle=False))
    ref = dict(np.load(folder / "reference.npz", allow_pickle=False))
    result = {"tests": {}}
    for name, opts in info["tests"].items():
        release = opts.get("release", False)
        servo = Servo(
            folder, opts["mode"], release=release, balanced=opts.get("balanced", False)
        )
        n = opts["n"]
        soft = opts.get("soft", False)
        u = np.empty((n, 22))
        ff = np.empty_like(u)
        times = np.empty((repeat, n))
        series = (
            (inputs[name + "_enc"],)
            if release
            else tuple(
                inputs[name + "_" + key]
                for key in ("enc", "reference", "target", "velocity", "acceleration")
            )
        )
        age = opts["age_s"]
        for j in range(repeat):
            servo.reset()
            for i, args in enumerate(zip(*series, strict=True)):
                start = perf_counter_ns()
                if release:
                    command, feed = servo.reopen(
                        *args,
                        elapsed_ms=i * 2,
                        encoder_ms=opts["encoder_ms"],
                        estimate_ms=opts["estimate_ms"],
                        soft=soft,
                        staged=opts.get("staged", False),
                    )
                else:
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
        if soft:
            assert (
                np.max(
                    abs(
                        servo.gain_scale(np.arange(n) * 2)[0] - ref[name + "_authority"]
                    )
                )
                < 1.0e-12
            )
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
