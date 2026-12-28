"""Separate mechanical cross-coupling from a shared object in the hand.

Test a single target axis with 21 other fixed references, or explicitly
allow a bounded supporting motion on that same finger.
Compare to the exact same initial state with no pulse. All contact and
object channels are strictly diagnostics.
"""

import argparse
from copy import copy
from dataclasses import asdict, replace
from multiprocessing import get_context

import mujoco as mj
import numpy as np
from glove_accuracy import minimum_jerk, reference_model, rne
from glove_contact import CUT, simulate
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_phase import DIGIT, Sequence
from glove_response import read_weights
from glove_servo import CONTACT_GAINS
from spin import HIGH, LOW

START = CUT + 300
J = 9
RAMP = 640
SETTLE = 1100
TRANSFER_MS = 1500
PAD_POLICIES = ("pad", "pad_local")
HELPERS = ("tangent", "learned", *PAD_POLICIES)
AFTER_TRANSFER = ("seated", *HELPERS)


def counterflex(q):
    """Linearized pad-normal displacement within the middle finger alone.

    Use a planar 47/31/19 mm finger. Approximate a distributed pad direction
    between the two distal segments. No object pose or force input.
    """
    pip, dip = q[11], q[12]
    arms = np.array(
        [
            47.0 * np.cos(pip + 0.75 * dip),
            31.0 * np.cos(0.75 * dip),
            19.0 * np.cos(0.25 * dip),
        ]
    )
    g = np.cumsum(arms[::-1])[::-1]
    return -g[0] * g[1:] / (g[1:] @ g[1:] + 1.0e-8)


def pad_step(m, d, axis):
    """Damped least squares for the nominal pad on the same finger only."""
    same = DIGIT == DIGIT[axis]
    finger = int(m.jnt_bodyid[np.flatnonzero(same)[-1]])
    (pad,) = [
        i
        for i in np.flatnonzero(m.geom_bodyid == finger)
        if m.geom_contype[i] != 0 and "elastomer" in m.geom(i).name
    ]
    point = d.xpos[finger] + d.xmat[finger].reshape(3, 3) @ m.geom_pos[pad]
    jac = np.empty((3, 22))
    mj.mj_jac(m, d, jac, None, point, finger)
    same[axis] = False
    other = jac[:, same]
    helper = np.zeros(22)
    helper[same] = -other.T @ np.linalg.solve(
        other @ other.T + 0.005**2 * np.eye(3), jac[:, axis]
    )
    return helper / max(1.0, np.linalg.norm(helper) / 2.5)


def tangent_step(ctl, axis, y, command, feed, *, pad=False):
    """Keep the local estimate of contact work small, using one digit only.

    Approximate the direction of the constraint wrench with the quasi-static
    residual of the unladen finger. No object, contact or measured torque.
    Minimize (g_j + g_other @ h)^2 + (0.05 Nm)^2 * ||h||^2 over helpers h,
    then bound the norm to one degree of helper travel per degree requested.
    """
    m, d = reference_model(True)
    gravity = np.zeros(22)
    zero = np.zeros(22)
    rne(m, d, y, zero, zero, gravity)
    g = ctl.kp * (command - y) + feed - gravity
    spring = ctl.glove
    if spring is not None:
        # Read the mid-curve without changing the predictor's slip state.
        g[spring.indices] += spring.value(*spring.where(y), spring.effort)
    same = DIGIT == DIGIT[axis]
    if np.linalg.norm(g[same]) < 0.05:
        return zero
    if pad:
        return pad_step(m, d, axis)
    demand = g[axis]
    g[~same] = 0.0
    g[axis] = 0.0
    helper = -g * demand / (g @ g + 0.05**2)
    return helper / max(1.0, np.linalg.norm(helper))


class Transfer:
    """Seat the object by handing off motor support to the passive torque."""

    def apply(self, y, i, previous, ff):
        elapsed = i - CUT
        if elapsed == 0:
            self.original = previous.copy()
            self.bias = ff.copy()
            self.filtered = y.copy()
        if elapsed < SETTLE:
            self.filtered += 0.14 * (y - self.filtered)
        a = minimum_jerk(min(RAMP, elapsed), RAMP)[0]
        desired = self.original + a * (self.filtered - self.original)
        u = desired.clip(LOW, HIGH)
        return u, (1.0 - a) * self.bias, int(np.count_nonzero(desired != u))


class Probe(Sequence):
    def __init__(self, step, policy, duration_ms=1500, axis=J, *, timing=None):
        if axis not in range(22) or (axis != J and policy in ("finger", "compliant")):
            raise ValueError("The planar compensation model is for the middle MCP only")
        self.axis = axis
        self.helpers = read_weights()[:, axis] if policy == "learned" else None
        kwargs = (
            {"jitter_ms": timing.jitter_ms, "rate": timing.rate, "seed": timing.seed}
            if timing
            else {}
        )
        super().__init__(False, "guard", "recover" if timing else "plan", **kwargs)
        self.transfer = Transfer() if policy in AFTER_TRANSFER else None
        self.delay = TRANSFER_MS if self.transfer is not None else 0
        self.duration_ms = duration_ms
        self.step = step
        self.policy = policy
        self.stabilize = policy != "baseline"

    def closing(self, measured):
        q, v, a = super().closing(measured)
        # Keep gripping with no reset while holding the test instrument.
        q, v, a = [
            np.pad(x, ((0, self.duration_ms), (0, 0)), mode="edge") for x in (q, v, a)
        ]
        t = np.arange(len(q)) - START - self.delay
        for z, f in zip((q, v, a), minimum_jerk(t, 200), strict=True):
            z[:, self.axis] += self.step * f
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
        if i < CUT + self.delay:
            return self.transfer.apply(y, i, previous, ff)
        k = min(i + 3, len(self.nominal) - 1)
        if i == CUT + self.delay:
            self.pose = y.copy()
            self.command = previous.copy()
            self.balance = ff.copy()
            if self.policy in HELPERS:
                helper = self.helpers
                if helper is None:
                    helper = tangent_step(
                        ctl, self.axis, y, previous, ff, pad=self.policy in PAD_POLICIES
                    )
                amount = self.nominal[:, self.axis] - self.nominal[CUT, self.axis]
                self.nominal += amount[:, None] * helper
            if self.policy == "finger":
                self.nominal[:, 11:13] += (self.nominal[:, J] - self.nominal[CUT, J])[
                    :, None
                ] * counterflex(y)[None, :]
            ctl.reset()
            if self.policy == "pad_local":
                # Temporarily double only the integral slope during the
                # anchored interval. Keep the calibrated slow P and limits.
                # The original controller resumes on release.
                self.anchored = copy(ctl)
                self.anchored.g = replace(ctl.g, hold_trim=17.0)
                self.anchored.reset()
        if self.policy == "pad_local":
            ctl = self.anchored
        # Capture a compliant equilibrium, without integrating the error
        # between an obstructed grip and its unloaded target.
        measured = self.pose + self.nominal[t] - self.nominal[CUT]
        goal = self.pose + self.nominal[k] - self.nominal[CUT]
        _, delta = ctl.update(
            y, measured, goal, lead[k] - lead[CUT + 3], age_s=(i - t + 2) * 0.001
        )
        u = self.command + (self.nominal[k] - self.nominal[CUT])
        if self.policy == "compliant":
            # Leave the same finger's two distal joints compliant about
            # the existing motor setpoints. No changes to their commands.
            delta[11:13] = 0.0
        rate = self.balance + delta
        return (
            u.clip(LOW, HIGH),
            rate.clip(-ctl.limit, ctl.limit),
            int(np.count_nonzero((u < LOW) | (u > HIGH))),
        )


def run(pair):
    dest, i, spec, policy, system, model, dwell, damper, axes, save_response = pair
    c = replace(
        spec,
        mode="powered",
        duration=dwell * 0.001,
        system=system,
        model=model,
        damper=damper,
    )
    sign = 1.0 if i % 2 == 0 else -1.0
    # Only the pulse changes. Reuse one identical quiet trial per hand.
    timing = c if policy in AFTER_TRANSFER else None
    if timing:
        c = replace(c, close="guard", release="recover")
    else:
        c = replace(c, close="guard", release="plan", jitter_ms=0.0, rate=0.0)
    base, b = simulate(c, sequence=Probe(0.0, policy, dwell, timing=timing))
    records = {}
    response = []
    for axis in axes:
        label = i if len(axes) == 1 else f"{i:03}_{axis:02}"
        test, t = simulate(
            c, sequence=Probe(np.deg2rad(sign), policy, dwell, axis, timing=timing)
        )
        records[label] = measure(dest, label, policy, axis, i, sign, base, b, test, t)
        if save_response:
            w = slice(records[label]["start_ms"], int(t["stop"]), 10)
            response.append(sign * np.rad2deg(t["q"][w, :22] - b["q"][w, :22]))
    if save_response:
        np.savez_compressed(
            dest / f"response_{i:03}.npz",
            step_deg=np.stack(response, axis=-1),
            seed=c.seed,
        )
    return records


def measure(dest, label, policy, axis, i, sign, base, b, test, t):
    other = DIGIT != DIGIT[axis]
    still = other if policy in ("finger", *HELPERS) else np.arange(22) != axis
    end = int(t["stop"])
    start = START - 4 + (TRANSFER_MS if policy in AFTER_TRANSFER else 0)
    np.testing.assert_array_equal(b["q"][: start + 1], t["q"][: start + 1])
    np.testing.assert_array_equal(
        b["command"][start:end, still], t["command"][start:end, still]
    )
    window = slice(start, end)
    x = t["q"][window] - b["q"][window]
    delta = np.rad2deg(x[:, :22])
    force = t["contacts"][window, :6].sum(1)
    raw = np.rad2deg(t["q"][window, :22] - t["q"][start, :22])
    contact = 1 + DIGIT[axis]
    item = {
        "policy": policy,
        "target_before_N": float(b["contacts"][start - 100 : start, contact].mean()),
        "target_min_N": float(t["contacts"][window, contact].min()),
        "target_mean_N": float(t["contacts"][window, contact].mean()),
        "normal_by_digit_N": t["contacts"][window, 1:6].mean(0).tolist(),
        "min_digits_touching": int((t["contacts"][window, 1:6] > 0.1).sum(1).min()),
        "start_ms": start,
        "axis": axis,
        "digit": int(DIGIT[axis]),
        "command_delta_deg": np.rad2deg(
            t["command"][end - 1] - b["command"][end - 1]
        ).tolist(),
        "raw_peak_other_deg": float(abs(raw[:, other]).max()),
        "raw_actual_deg": float(sign * raw[-250:, axis].mean()),
        "tail_pp_all_deg": float(np.ptp(raw[-250:], axis=0).max()),
        "final_600ms_pp_deg": float(np.ptp(raw[-600:], axis=0).max()),
        "idle_600ms_pp_deg": float(
            np.rad2deg(np.ptp(b["q"][end - 600 : end, :22], axis=0)).max()
        ),
        "other_600ms_pp_deg": float(np.ptp(raw[-600:, other], axis=0).max()),
        "final_600ms_other_deg": float(abs(delta[-600:, other]).max()),
        "peak_motor_ratio": float((abs(t["tau"][window]) / t["limit"]).max()),
        "sequence": i,
        "sign": sign,
        "trial": test["test"],
        "both_retained": bool(base["retained"] and test["retained"]),
        "bench_contact": bool(
            base["support_peak_N"] > 0.01 or test["support_peak_N"] > 0.01
        ),
        "actual_deg": sign * float(delta[-250:, axis].mean()),
        "commanded_deg": sign
        * float(np.rad2deg(t["command"][end - 1, axis] - b["command"][end - 1, axis])),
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
    if "buffer" in base["test"]:
        # Measure any consequence of the local stop for the rest of the hand.
        low, high = reference_model(True)[0].jnt_range[:22].T
        q = t["q"][window, :22]
        item.update(
            buffer_peak_Nm=float(t["passive"][window, 17].max()),
            buffer_quiet_peak_Nm=float(b["passive"][window, 17].max()),
            past_stop_deg=float(
                np.rad2deg(np.maximum(low - q, q - high).clip(min=0).max())
            ),
            largest_other_axis=int(np.argmax(np.where(other, abs(delta).max(0), -1))),
        )
    if i < 2:
        np.savez_compressed(
            dest / f"example_{label}.npz",
            q=t["q"][window],
            idle=b["q"][window],
            change_deg=delta,
            normal=force,
        )
    return item


def main(o):
    dest = OUT / o.run / "coupling"
    dest.mkdir(exist_ok=True, parents=True)
    physical = list(block("cylinder", o.n, o.seed))
    if o.fitted:
        from glove_balance import weights
        from glove_buffer import Hardware

        physical = [
            (
                i,
                Hardware(
                    **asdict(c),
                    thumb=0.5,
                    springs=True,
                    ratios=weights(),
                    buffer=o.buffer,
                ),
            )
            for i, c in physical
        ]
    if o.both_directions:
        physical = [(2 * i + j, c) for i, c in physical for j in (0, 1)]
    tasks = [
        (
            dest,
            i,
            replace(c, control=o.control),
            o.policy,
            o.system,
            o.model,
            o.dwell_ms,
            o.damper,
            tuple(range(22)) if o.all_axes else (J,),
            o.save_response,
        )
        for i, c in physical
    ]
    with get_context("spawn").Pool(o.jobs) as pool:
        data = {}
        for part in pool.imap(run, tasks):
            data.update(part)
            print(len(data), "measurements", flush=True)
    summary = {
        "n": len(data),
        "retained": sum(v["both_retained"] for v in data.values()),
        "violations": sum(v["command_violations"] for v in data.values()),
    }
    fields = (
        "actual_deg",
        "commanded_deg",
        "raw_peak_other_deg",
        "raw_actual_deg",
        "tail_pp_all_deg",
        "peak_motor_ratio",
        "final_600ms_pp_deg",
        "idle_600ms_pp_deg",
        "other_600ms_pp_deg",
        "final_600ms_other_deg",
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
    p.add_argument("--system", choices=("torsion", "spiral"), default="torsion")
    p.add_argument("--model", choices=("linear", "elastic", "memory"), default="memory")
    p.add_argument(
        "--policy",
        choices=("baseline", "anchor", "finger", "compliant", *AFTER_TRANSFER),
        default="baseline",
    )
    p.add_argument("--all-axes", action="store_true")
    p.add_argument("--both-directions", action="store_true")
    p.add_argument("--save-response", action="store_true")
    p.add_argument(
        "--fitted", action="store_true", help="Install the frozen fitted elements"
    )
    p.add_argument(
        "--buffer", action="store_true", help="Include the local metacarpal stop"
    )
    p.add_argument("--control", choices=tuple(CONTACT_GAINS), default="guarded")
    p.add_argument("--seed", type=int, default=128913)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--dwell-ms", type=int, default=1500)
    p.add_argument("--damper", type=float, default=0.0)
    o = p.parse_args()
    if o.buffer and not o.fitted:
        p.error("The buffer cohort requires --fitted")
    if o.fitted and o.system != "spiral":
        p.error("The fitted elements require --system spiral")
    if o.save_response and not (o.all_axes and o.policy == "seated"):
        p.error("Response identification needs all individual axes after transfer")
    if o.all_axes and o.policy in ("finger", "compliant"):
        p.error("The planar middle MCP model cannot test all axes")
    if o.policy in AFTER_TRANSFER and o.dwell_ms < 1200 + TRANSFER_MS:
        p.error("A seated pulse needs at least 2700 ms")
    if o.dwell_ms < 1200 or o.dwell_ms % 2 or o.damper < 0:
        p.error("Use an even hold of at least 1200 ms and non-negative damping.")
    main(o)
