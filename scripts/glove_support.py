"""Paired comparison of powered posture, spring-supported equilibrium and power loss.

The --timed option applies identical pickup schedules in every condition.
After pickup, the support transfer sees only encoder angles. Never change the
spring, object or torque limit during the hold.
"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from time import monotonic

import numpy as np
from glove_contact import CUT, simulate
from glove_coupling import SETTLE, Probe, Transfer
from glove_cycles import Cycle, block, trial
from glove_isolation import OUT
from glove_model import write_json
from glove_servo import CONTACT_GAINS

CONDITIONS = ("stock", "cancel", "transfer", "off")
TESTS = ("reserve", "brace")


class Support(Probe):
    """Preserve the built-in torque during a static grip.

    Ramp position and bias toward the measured posture and zero feedforward
    over 640 ms. Keep local velocity feedback. Freeze the new reference once
    that posture has settled. The gains and actuator limits do not change.
    """

    def __init__(self, duration_ms, *, timing=None, policy="transfer"):
        super().__init__(0.0, "anchor", duration_ms, timing=timing)
        self.transfer = Transfer()
        self.policy = policy
        self.trim = np.zeros(22)

    def maintain(self, ctl, y, i, t, previous, ff, lead):
        u, torque, clips = self.transfer.apply(y, i, previous, ff)
        if self.policy == "reserve":
            # Retain 15% of the former motor equilibrium throughout.
            beta = 0.15
            u = (1 - beta) * u + beta * self.transfer.original
            torque = (1 - beta) * torque + beta * self.transfer.bias
        if self.policy == "brace" and i >= CUT + SETTLE:
            # Slow, bounded reaction to encoder drift. Each joint only uses
            # its own angle. Do not continue driving into an obstruction.
            if i == CUT + SETTLE:
                self.recent = y.copy()
            self.recent += 0.08 * (y - self.recent)
            e = u - self.recent
            e = np.sign(e) * np.maximum(abs(e) - np.deg2rad(0.12), 0.0)
            limit = 0.05 * ctl.limit
            self.trim = np.clip(self.trim + ctl.dt * 1.5 * ctl.kp * e, -limit, limit)
            torque = np.clip(self.trim + 0.4 * ctl.kp * e, -limit, limit)
        return u, torque, clips


def execute(spec, policy, *, timed=False):
    off = policy == "off"
    c = replace(
        spec,
        system="stock" if policy == "stock" else "spiral",
        close="guard",
        release="recover",
        damper=1.0,
        feedback_ms=230,
        blend_ms=150,
        mode="soft_cut" if off else "powered",
        fade_ms=520 if off else 0,
    )
    duration = round(c.duration * 1000)
    if off:
        x, r = trial(c)
    else:
        if not timed:
            # The historical powered trials used the nominal schedule.
            c = replace(c, release="plan", jitter_ms=0.0, rate=0.0)
        timing = c if timed else None
        seq = (
            Support(duration, timing=timing, policy=policy)
            if policy in ("transfer", *TESTS)
            else Probe(0.0, "anchor", duration, timing=timing)
        )
        x, r = simulate(c, sequence=seq)
    a, b = CUT, int(r["stop"])
    s = a + 1500
    q = r["q"]
    h = r["tau"][s:b]
    last = q[b - 1000 : b, :22]
    changes = np.rad2deg(q[s:b, :22] - q[a, :22])
    result = {
        "policy": policy,
        "schedule": "timed" if timed or off else "nominal",
        "normal_by_digit_N": x["normal_by_digit_N"],
        "test": x["test"],
        **{
            k: x[k]
            for k in [
                "aligned",
                "retained",
                "support_peak_N",
                "final_normal_N",
                "min_normal_N",
                "min_opposed_x_N",
                "drift_mm",
                "rotation_deg",
                "inclination_deg",
                "torque_cost_Nm2",
                "final_slope_mm_s",
                "terminal_torque_pp_Nm",
                "depth_self_mm",
                "depth_prop_mm",
                "terminal_deg",
                "snapshots",
                "external",
                "actuator_replay_error_Nm",
            ]
        },
        "static_cost_Nm2": float((h**2).sum(1).mean()),
        "motor_rms_Nm": np.sqrt((h**2).mean(0)).tolist(),
        "last_pp_deg": float(np.rad2deg(np.ptp(last, axis=0)).max()),
        "change_deg": float(abs(changes).max()),
        "shift_rms_deg": float(np.sqrt((changes[-600:] ** 2).mean())),
        "peak_motor_ratio": float((abs(r["tau"][:b]) / r["limit"]).max()),
        "terminal_motor_ratio": float((abs(h) / r["limit"]).max()),
        "firmware_violations_full": x["firmware_violations"],
        "max_active_compression_mm": float(np.max(r["contacts"][s:b, 10])),
        "outside_filtered_count": int(r["clips"][a:b:2].sum()),
        "ended_on_table": bool(x["support_peak_N"] > 0.01),
        "static_work_J": float(
            np.maximum(h * np.diff(q[s : b + 1, :22], axis=0), 0).sum()
        ),
    }
    return result, r


def process(job):
    name, c, policy, out, save, timed = job
    result, r = execute(c, policy, timed=timed)
    if save:
        b = int(r["stop"])
        np.savez_compressed(
            out / (name + ".npz"),
            **{
                k: r[k][:b:5]
                for k in ["q", "tau", "command", "passive", "contacts", "feed"]
            },
            dt=0.005,
            first=CUT,
        )
    write_json(out / (name + ".json"), result)
    return name, result


def main(opts):
    dest = OUT / opts.run / "support"
    dest.mkdir(exist_ok=True, parents=True)
    cases = [
        (i, replace(c, duration=opts.seconds, solver=opts.solver, control=opts.control))
        for i, c in block("cylinder", opts.n, opts.seed)
    ]
    if not opts.n:
        cases = [
            (
                0,
                Cycle(
                    shape="cylinder",
                    init="ready",
                    duration=opts.seconds,
                    solver=opts.solver,
                    control=opts.control,
                ),
            )
        ]
    jobs = [
        (f"{i:03}_{p}", c, p, dest, i == 0, opts.timed)
        for i, c in cases
        for p in opts.conditions
    ]
    rows = {}
    t = monotonic()
    with get_context("spawn").Pool(opts.jobs) as pool:
        for name, row in pool.imap_unordered(process, jobs):
            rows[name] = row
            print(
                len(rows),
                len(jobs),
                name,
                row["retained"],
                row["aligned"],
                round(row["static_cost_Nm2"], 4),
                round(row["drift_mm"], 3),
                round(row["rotation_deg"], 3),
                round(monotonic() - t, 1),
                flush=True,
            )
    write_json(dest / "metrics.json", dict(sorted(rows.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=0, help="0 for the nominal case")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--run", default="grip")
    p.add_argument(
        "--solver", choices=("native", "tangent", "firmer", "noslip"), default="native"
    )
    p.add_argument("--seed", type=int, default=46511370)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument(
        "--timed",
        action="store_true",
        help="Apply the same timing perturbations to powered and off trials",
    )
    p.add_argument("--control", choices=tuple(CONTACT_GAINS), default="guarded")
    p.add_argument(
        "--conditions", nargs="+", choices=(*CONDITIONS, *TESTS), default=CONDITIONS
    )
    opts = p.parse_args()
    if opts.seconds < 3 or opts.n < 0:
        p.error("At least three seconds and a non-negative pairing count are required")
    main(opts)
