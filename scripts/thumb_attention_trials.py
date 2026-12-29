"""Online guard through the Rust framework, plus matched counterfactual trajectories."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import atexit
import csv
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import thumb_attention as policy
import thumb_trials
from thumb_attention_data import SCALE, average_features, cases, commands, encoders
from thumb_once_camera import Camera, exposure


class Joints(ct.Structure):
    _fields_ = [("q", ct.c_int32 * 22)]


class Reply(ct.Structure):
    _fields_ = [("seq", ct.c_uint32), ("command", Joints)]


@lru_cache
def platform():
    lib = ct.CDLL(
        str(
            policy.POLICY.parents[1]
            / "deploy/thumb_gate/target/release/libthumb_gate.so"
        )
    )
    lib.begin.argtypes = [Joints] * 4 + [ct.c_uint32]
    lib.begin.restype = ct.c_bool
    lib.advance.argtypes = [ct.c_uint32, Joints, Joints]
    lib.advance.restype = Reply
    lib.finish.argtypes = [ct.c_int32] * 3 + [ct.c_bool]
    lib.finish.restype = ct.c_int32
    m = thumb_trials.template()
    assert all(m.joint(i).name.startswith("right_") for i in range(22))
    lo, hi = np.rint(m.actuator_ctrlrange.T * SCALE).astype(np.int32)
    assert all(np.array_equal(commands(i)[:360], commands(1)[:360]) for i in (0, 3))
    step = np.maximum(
        1,
        np.max(
            [abs(np.diff(commands(i), axis=0)).max(axis=0) for i in (0, 1, 3)], axis=0
        ),
    )
    return lib, [
        Joints.from_buffer_copy(x.copy()) for x in (lo, hi, commands(1)[0], step)
    ]


@lru_cache
def camera():
    shared = Camera()
    # Release the cached renderer before EGL and its context are torn down.
    atexit.register(shared.renderer.close)
    return shared


def local_skill(name):
    if name == "reliable":
        from thumb_reliable import Reliable

        return Reliable()
    if name == "adaptive":
        from thumb_reliable_drift import Adaptive

        return Adaptive()
    return policy.Local(name)


class Driver:
    skill = staticmethod(local_skill)

    def __init__(self, seed, name, *, thumb_error=None):
        self.lib, args = platform()
        self.local = self.skill(name)
        self.seed = seed
        self.noise = np.random.default_rng([5720, seed]).normal(0, 50, (1150, 22))
        self.noise[301:351, :5] = np.random.default_rng([5719, seed]).normal(
            0, 50, (50, 5)
        )
        if thumb_error is not None:
            self.noise[1:351, :5] = thumb_error
        self.frames = 0
        self.image = None
        self.snapshot = None
        self.q = np.empty((50, 5))
        self.seq = 0
        if not self.lib.begin(
            *args,
            (
                "guard",
                "C",
                0,
                1,
                3,
                "joint",
                "sparse",
                "band",
                "reliable",
                "adaptive",
                "timed",
                "fixed350",
                "blind",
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
                "shifted",
                "recheck",
            ).index(name),
        ):
            raise RuntimeError("delegate rejected")

    def __call__(self, t, q):
        enc = np.rint((q[:22] * 1e6 + self.noise[t]) / 100).astype(np.int32) * 100
        if 301 <= t <= 350:
            self.q[t - 301] = q[:5]
        if t == 350:
            self.snapshot = q.copy()  # audit and counterfactual renderer only
        if self.local.sample(t, enc):
            self.image = exposure(camera(), q, self.seed)
            self.frames += 1
        action = self.local.update(t, self.image if t == 360 else None)
        return self.dispatch(t, enc, commands(action)[t])

    def dispatch(self, t, enc, command):
        target = Joints.from_buffer_copy(command)
        report = self.lib.advance(t, Joints.from_buffer_copy(enc * 1000), target)
        if report.seq != self.seq + 1:
            raise RuntimeError(("command rejected", t))
        self.seq = report.seq
        return np.frombuffer(report.command, dtype=np.int32) / SCALE


def run(case, name, *, thumb_error=None):
    group, seed, sub = case
    driver = Driver(seed, name, thumb_error=thumb_error)
    result = thumb_trials.trial(("refined", group, seed, sub, -1), driver=driver)
    return driver, assess(driver, result)


def assess(driver, result, *, held=0):
    # trial has returned, physics is stopped, no queue or live device remains.
    verdict = driver.lib.finish(
        result["turn"] and result["stable"],
        result["safe"],
        result["solo"],
        driver.seq + held == 1150,
    )
    if verdict != result["passed"]:
        raise RuntimeError(("assessment", result, verdict))
    result.update(writes=driver.seq, closed=int(verdict in (0, 1)))
    return result


def compare(case):
    group, seed, sub = case
    d, r = run(case, "guard")
    outputs = {d.local.action: r}
    if d.frames:
        rgb = d.image
    else:
        # Offline control arm only. Never sent back to the online run.
        rgb = exposure(camera(), d.snapshot, seed)
    obs = policy.features(rgb)
    c = policy.choose(policy.rules()[1], obs)
    x = average_features(encoders(d.q, seed))
    assert np.array_equal(d.local.sums, x)
    assert d.frames == int(policy.decide("guard", x) == "C")
    assert d.local.action == (c if d.frames else 1)
    rows = []
    for a in sorted({1, 3, c}):
        if a not in outputs:
            other, outputs[a] = run(case, a)
            np.testing.assert_array_equal(other.snapshot, d.snapshot)
            assert not other.frames and other.local.action == a
        rows.append(
            {
                **{
                    k: v for k, v in outputs[a].items() if k not in ("writes", "closed")
                },
                "policy": "guard" if a == d.local.action else "counterfactual",
                "action": a,
                "writes": outputs[a]["writes"],
                "closed": outputs[a]["closed"],
            }
        )
    record = {
        "group": group,
        "seed": seed,
        "substeps": sub,
        "C": c,
        "x": obs[0] if obs is not None else "",
        "y": obs[1] if obs is not None else "",
        "guard_action": d.local.action,
        "guard_frames": d.frames,
        "passed": r["passed"],
    }
    for label, noise, bias in [
        ("normal", 50, 0),
        ("noisy", 200, 0),
        ("shift", 50, 100),
    ]:
        values = average_features(encoders(d.q + bias / 1e6, seed, noise))
        record.update({f"{label}_{i}": z for i, z in enumerate(values)})
    return record, rows


def suite(n, transfer):
    yield from cases(1300000, n)
    yield from cases(1400000, transfer, (("draft", 4), ("light", 4), ("pose", 1)))


def evaluate(out, n, transfer, jobs):
    out.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(jobs) as pool,
        (out / "samples.csv").open("w", newline="") as f,
        (out / "physics.csv").open("w", newline="") as g,
    ):
        for i, (record, rows) in enumerate(pool.map(compare, suite(n, transfer))):
            if not i:
                w = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                v = csv.DictWriter(g, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                v.writeheader()
            w.writerow(record)
            v.writerows(rows)
            if i % 100 == 0:
                print(i, flush=True)
                f.flush()
                g.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", default=256, type=int)
    p.add_argument("--transfer", default=96, type=int)
    p.add_argument("--jobs", default=6, type=int)
    args = p.parse_args()
    evaluate(args.out, args.count, args.transfer, args.jobs)
