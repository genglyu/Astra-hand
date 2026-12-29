"""Matched simulation through Weftlark, including contact-triggered Ask, Advise and Resume."""

import argparse
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_attention_trials import Driver, assess, camera
from thumb_once import features
from thumb_once_camera import exposure
from thumb_probe import SLOTS, alarm, choose_pulse, command, evidence, model, review
from thumb_probe_data import split
from thumb_probe_trials import Sense
from thumb_timing import image_input, look, pick
from thumb_timing_data import SCALE, targets, write_csv
from thumb_trials import trial

ARMS = (
    "retuned",
    "calibrate",
    "probe_fixed",
    "probe_local",
    "probe_gate",
    "probe_full",
    "probe350",
    "raw_probe",
    "passive",
    "passive_full",
)
STRESS = ("heavy", "lightweight", "miss", "drop", "late", "start")
ADVICE = (
    "hold.replan",
    "launch.checked",
    "catch.visual",
    "catch.fallback",
    "support.recheck",
)


@lru_cache
def delay_tree():
    return np.load(
        Path(__file__).resolve().parents[1] / "controls/thumb_delay.npy",
        allow_pickle=False,
    )


class Session(Driver):
    @staticmethod
    def skill(name):
        return model()

    def __init__(self, case, name, stress):
        _, s, _, mode = case
        super().__init__(s, name)
        for f, n in [(self.lib.ask_contact, 1), (self.lib.advise_contact, 2)]:
            f.argtypes = [ct.c_uint32] * n
            f.restype = ct.c_bool
        self.recheck = name == "recheck"
        self.shifted = name in ("shifted", "recheck")
        self.delay = 0
        self.name = "probe_full" if self.shifted else name
        self.probe = name not in ("retuned", "calibrate", "passive", "passive_full")
        ref = self.local["ref" if self.probe else "rest"]
        self.servo = Sense(s, mode, ref, name not in ("retuned", "raw_probe"), stress)
        self.est = self.servo.estimate
        self.pulse = int(self.local["fixed"])
        self.action = 112
        self.shots = []
        self.event = -1
        self.hint = ""
        self.advice = ""
        self.resumed = -1
        self.held = 0
        self.obs = None
        self.slot = -1
        self.last = None

    def x(self, t):
        return evidence(self.servo.encoder[None, :, :13], self.est.force[None], t)[0]

    def observe(self, t, q):
        z = self.est.force
        if self.shots and t == self.shots[-1] + 10:
            obs = features(self.image)
            if t == self.event + 10 and self.event >= 0:
                self.advice = review(self.event, z, obs, self.recheck)
                self.hint = self.advice
                if not self.lib.advise_contact(t, ADVICE.index(self.advice)):
                    raise RuntimeError("review rejected")
                if self.advice == "catch.fallback":
                    obs = None
            self.obs = image_input([obs])[0] if obs is not None else None
        if t not in SLOTS or self.advice == "hold.replan":
            return
        i = SLOTS.index(t)
        mismatch = (
            self.name in ("probe_full", "passive_full")
            and self.event < 0
            and alarm(t, z)
        )
        voluntary = not self.shots and (
            (
                self.name in ("probe_full", "passive_full", "probe_gate")
                and look(self.local, i, self.x(t))
            )
            or (self.name == "probe350" and t == 350)
        )
        if mismatch:
            if not self.lib.ask_contact(t):
                raise RuntimeError("help rejected")
            self.event = t
        if mismatch or voluntary:
            self.slot = i
            self.shots.append(t)
            self.image = exposure(camera(), q, self.seed)

    def __call__(self, t, q):
        if t <= 370:
            self.observe(t, q)
        if t == 109 and self.advice == "support.recheck":
            # Five fresh consecutive readings before committing to launch.
            self.advice = (
                "launch.checked"
                if np.all(
                    (0.12 <= self.est.force[105:110])
                    & (self.est.force[105:110] <= 0.155)
                )
                else "hold.replan"
            )
        if t == 109 and self.name not in ("retuned", "calibrate", "probe_fixed"):
            self.pulse = choose_pulse(self.local["launch"], self.est.pre())
            if self.shifted:
                self.delay = choose_pulse(delay_tree(), self.est.pre())
        if t == 370 and self.name in (
            "probe_gate",
            "probe_full",
            "passive_full",
            "probe350",
        ):
            self.action = pick(self.local, self.slot, self.x(t), self.obs)
        if self.advice == "hold.replan":
            target = targets(112)[0]
        elif t >= 370:
            target = targets(self.action)[t]
        else:
            target = command(self.pulse, self.probe)[
                max(109, t - self.delay) if self.delay else t
            ]
        if self.event >= 0 and self.event <= t <= self.event + 10:
            # The actuator retains its target. No write or fictitious acknowledgement.
            if not np.array_equal(target, self.last):
                raise RuntimeError("target must stay stationary during review")
            self.held += 1
            return self.last / SCALE
        if self.event >= 0 and t == self.event + 11:
            self.resumed = t
        self.last = target
        return self.dispatch(t, self.servo.encoder[t], target)


def run(case, name, stress="normal", *, log_support=False):
    g, s, b, mode = case
    d = Session(case, name, stress)
    r, trace = trial(("refined", g, s, b, -1), True, driver=d, servo=d.servo)
    r = assess(d, r, held=d.held)
    est = d.est

    def rms(x):
        return round(np.sqrt(np.mean(x[:13] ** 2)), 5)

    # Audit only, after the last command. Separate persistent error and measured residual.
    raw = d.servo.actual
    persistent = (
        d.servo.error[109]
        - np.random.default_rng([21307, s]).normal(0, 50, (1150, 22))[109]
    )
    extra = {}
    if d.shifted:
        from thumb_probe_delay import physical

        extra = {"delay": d.delay, **physical(trace["load"], b)}
    if log_support:
        extra.update(
            hint=d.hint,
            last5_min=min(est.force[105:110]),
            last5_max=max(est.force[105:110]),
        )
    return {
        **r,
        **extra,
        "policy": name,
        "stress": stress,
        "mode": mode,
        "pulse": d.pulse,
        "action": d.action,
        "frames": len(d.shots),
        "shot": d.shots[0] if d.shots else -1,
        "ask": d.event,
        "advice": d.advice,
        "resume": d.resumed,
        "last_frame": d.shots[-1] if d.shots else -1,
        "held_ms": d.held,
        "launched": int(d.advice != "hold.replan"),
        "support_n": round(est.pre()[0], 6),
        "error_urad": rms(raw),
        "residual_urad": rms(raw - est.trim),
        "bias_urad": rms(persistent),
        "bias_residual_urad": rms(persistent - est.trim),
    }


def batch(job):
    case, stress, arms = job
    return [run(case, name, stress) for name in arms]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--jobs", type=int, default=15)
    p.add_argument("--stress", action="store_true")
    args = p.parse_args()
    work = (
        [
            (c, v, ("probe_gate", "probe_full"))
            for c in split("stress", 3)
            for v in STRESS
        ]
        if args.stress
        else [(c, "normal", ARMS) for c in split("test", 32)]
    )
    # Bound EGL usage independently of the CPU-only workers.
    optical = ("probe_full", "passive_full", "probe350")
    if not args.stress:
        work = [
            (c, stress, tuple(a for a in names if a not in optical))
            for c, stress, names in work
        ]
    with (
        ProcessPoolExecutor(min(4, args.jobs) if args.stress else args.jobs) as pool,
        ProcessPoolExecutor(4) as cameras,
    ):
        extra = (
            []
            if args.stress
            else [
                cameras.submit(batch, (c, "normal", optical)) for c in split("test", 32)
            ]
        )
        rows = []
        for i, rr in enumerate(pool.map(batch, work)):
            rows.extend(rr)
            if extra:
                rows.extend(extra[i].result())
            if i % 50 == 0:
                print(i, flush=True)
        write_csv(args.file, rows)
