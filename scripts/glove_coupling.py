"""Separate mechanical cross-coupling from a shared object in the hand.

One commanded MCP moves while the other 21 references are unchanged.
Compare to the exact same initial state with no pulse. All contact and
object channels are strictly diagnostics.
"""

import argparse
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import minimum_jerk
from glove_contact import CUT, simulate
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_phase import DIGIT, Sequence
from spin import HIGH, LOW

START = CUT + 300
J = 9


class Probe(Sequence):
    def __init__(self, step, policy):
        super().__init__(False, "guard", "plan")
        self.step = step
        self.policy = policy
        self.stabilize = policy != "baseline"

    def closing(self, measured):
        q, v, a = super().closing(measured)
        # Keep gripping with no reset while holding the test instrument.
        q, v, a = [np.pad(x, ((0, 1500), (0, 0)), mode="edge") for x in (q, v, a)]
        t = np.arange(len(q)) - START
        for z, f in zip((q, v, a), minimum_jerk(t, 200), strict=True):
            z[:, J] += self.step * f
        self.nominal = q.copy()
        return q, v, a

    def update(self, y, i, command):
        if i < CUT:
            return super().update(y, i, command)
        if i == CUT:
            # Do not let a planner give the other digits a new goal during
            # this test. Each motor keeps its ordinary feedback loop.
            command[i:] = (self.nominal[i:] + self.offset).clip(LOW, HIGH)

    def maintain(self, ctl, y, i, t, previous, ff, lead):
        k = min(i + 3, len(self.nominal) - 1)
        if i == CUT:
            self.pose = y.copy()
            self.command = previous.copy()
            self.balance = ff.copy()
            ctl.reset()
        # Capture a compliant equilibrium, without integrating the error
        # between an obstructed grip and its unloaded target.
        measured = self.pose + self.nominal[t] - self.nominal[CUT]
        goal = self.pose + self.nominal[k] - self.nominal[CUT]
        _, delta = ctl.update(
            y, measured, goal, lead[k] - lead[CUT + 3], age_s=(i - t + 2) * 0.001
        )
        u = self.command + (self.nominal[k] - self.nominal[CUT])
        rate = self.balance + delta
        return (
            u.clip(LOW, HIGH),
            rate.clip(-ctl.limit, ctl.limit),
            int(np.count_nonzero((u < LOW) | (u > HIGH))),
        )


def run(pair):
    dest, i, spec, policy = pair
    c = replace(spec, mode="powered", duration=1.5, system="torsion", damper=0.0)
    sign = 1.0 if i % 2 == 0 else -1.0
    tests = []
    for step in (0.0, np.deg2rad(sign)):
        tests.append(simulate(c, sequence=Probe(step, policy)))
    (base, b), (test, t) = tests
    other = DIGIT != DIGIT[J]
    end = int(t["stop"])
    start = START - 4
    np.testing.assert_array_equal(b["q"][: start + 1], t["q"][: start + 1])
    np.testing.assert_array_equal(
        b["command"][start:end, other], t["command"][start:end, other]
    )
    window = slice(start, end)
    x = t["q"][window] - b["q"][window]
    delta = np.rad2deg(x[:, :22])
    force = t["contacts"][window, :6].sum(1)
    item = {
        "sequence": i,
        "sign": sign,
        "trial": test["test"],
        "both_retained": bool(base["retained"] and test["retained"]),
        "bench_contact": bool(
            base["support_peak_N"] > 0.01 or test["support_peak_N"] > 0.01
        ),
        "actual_deg": sign * float(delta[-250:, J].mean()),
        "commanded_deg": sign
        * float(np.rad2deg(t["command"][end - 1, J] - b["command"][end - 1, J])),
        "max_change_by_joint_deg": abs(delta).max(0).tolist(),
        "peak_other_deg": float(abs(delta[:, other]).max()),
        "settled_other_deg": float(abs(delta[-250:, other]).max()),
        "peak_other_torque_Nm": float(
            abs(t["tau"][window, other] - b["tau"][window, other]).max()
        ),
        "delta_object_mm": float(np.linalg.norm(x[:, 22:25], axis=1).max() * 1000.0),
        "min_normal_N": float(force.min()),
        "support_peak_N": max(base["support_peak_N"], test["support_peak_N"]),
        "command_violations": int(
            base["firmware_violations"] + test["firmware_violations"]
        ),
    }
    if i < 2:
        np.savez_compressed(
            dest / f"example_{i}.npz",
            q=t["q"][window],
            idle=b["q"][window],
            change_deg=delta,
            normal=force,
        )
    return i, item


def main(o):
    dest = OUT / o.run / "coupling"
    dest.mkdir(exist_ok=True, parents=True)
    tasks = [(dest, i, c, o.policy) for i, c in block("cylinder", o.n, o.seed)]
    with get_context("spawn").Pool(o.jobs) as pool:
        data = dict(pool.imap(run, tasks))
    summary = {
        "n": len(data),
        "retained": sum(v["both_retained"] for v in data.values()),
        "violations": sum(v["command_violations"] for v in data.values()),
    }
    fields = (
        "actual_deg",
        "commanded_deg",
        "peak_other_deg",
        "settled_other_deg",
        "peak_other_torque_Nm",
        "delta_object_mm",
        "min_normal_N",
    )
    for k in fields:
        summary[k] = np.percentile(
            [v[k] for v in data.values()], [0, 50, 95, 100]
        ).tolist()
    print(summary)
    write_json(dest / "metrics.json", data)
    write_json(dest / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="dry")
    p.add_argument("--policy", choices=("baseline", "anchor"), default="baseline")
    p.add_argument("--seed", type=int, default=128913)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n", type=int, default=32)
    main(p.parse_args())
