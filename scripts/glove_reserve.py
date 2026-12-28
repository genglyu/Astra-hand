"""Separate physical elasticity, viscous damping and the hold control law.

Use the same commanded retention of the prior equilibrium in each plant.
Controller inputs are joint encoders and its own command history only.
"""

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import minimum_jerk
from glove_contact import CUT, simulate
from glove_control import Glove
from glove_coupling import RAMP
from glove_cycles import Monitor, block
from glove_hysteresis import nominal, thumb_variant
from glove_isolation import OUT
from glove_model import write_json
from glove_thumb import Sample, summarize
from glove_unload import Relax

PLANTS = ("stock", "damped", "passive")
PERCENT = (0, 50, 100)


@dataclass(frozen=True)
class Spec(Sample):
    springs: bool = True


class FixedReserve(Relax):
    """Interpolate from the common encoder transfer to the last motor command."""

    def __init__(self, c, percent, emulate):
        super().__init__(c, "transfer", "short")
        self.fraction = percent / 100.0
        self.virtual = (
            Glove(thumb_variant(nominal("memory", 0), c.thumb)) if emulate else None
        )
        self.emulated = np.zeros(22)
        self.peak = np.zeros(22)
        self.feed_clips = 0

    def update(self, y, i, command):
        super().update(y, i, command)
        if self.virtual:
            # Observe closure as well, retaining slider history through reversals.
            # Only measured positions feed this estimate. Physical damping remains.
            self.emulated[self.virtual.indices] = self.virtual.torque(y, None)

    def maintain(self, ctl, y, i, t, previous, ff, lead):
        u, torque, clips = self.transfer.apply(y, i, previous, ff)
        b = self.fraction
        u = (1 - b) * u + b * self.transfer.original
        torque = (1 - b) * torque + b * self.transfer.bias
        if self.virtual:
            portion = minimum_jerk(i - CUT, RAMP)[0] * self.emulated
            torque += portion
            self.peak = np.maximum(self.peak, abs(portion))
            self.feed_clips += int(np.count_nonzero(abs(torque) > ctl.limit))
        return u, torque.clip(-ctl.limit, ctl.limit), clips


def run(args):
    i, spec, kind, percent = args
    c = Spec(**asdict(spec), thumb=0.5, springs=kind == "passive")
    c = replace(
        c,
        system="stock" if kind == "stock" else "spiral",
        mode="powered",
        close="guard",
        release="recover",
        damper=1.0,
        feedback_ms=230,
        blend_ms=150,
        fade_ms=0,
        control="capped",
    )
    result = collect(c, kind, percent)
    return f"{i:03}_{kind}{percent:03}", result


def collect(
    c,
    kind,
    percent,
    *,
    clearance=None,
    diagnose=None,
    reference_law=None,
    test_spring=None,
    restore_plan=None,
):
    seq = FixedReserve(c, percent, kind == "active")
    if restore_plan is not None:
        if (
            not c.off
            or not getattr(c, "end_stops", False)
            or restore_plan not in ("unmodified", "buffer", "guard", "rebound")
        ):
            raise ValueError(
                "Restoration options apply only following a full power cut"
            )
        # These conditions change the timing of the opening spline only.
        if restore_plan == "unmodified":
            seq.method = "step"
        else:
            seq.edge_only = True
            seq.guard_extra = restore_plan in ("guard", "rebound")
            seq.allow_rebound = restore_plan == "rebound"
    if clearance is not None:
        seq.step_clearance = clearance
    x, r = simulate(
        c,
        sequence=seq,
        record=Monitor,
        reference_law=reference_law,
        test_spring=test_spring,
    )
    a, b = CUT, int(r["stop"])
    hold = r["tau"][a + 1500 : b]
    cost = float(np.mean((hold**2).sum(1)))
    result = {
        "static_cost_Nm2": cost,
        "motor_rms_Nm": np.sqrt((hold**2).mean(0)).tolist(),
    }
    result.update(summarize(result, r))

    def signature(t):
        return hashlib.sha256(np.ascontiguousarray(t)).hexdigest()

    result.update(
        test=x["test"],
        plant=kind,
        percent=percent,
        initial_sha256=signature(r["q"][0]),
        close_sha256=signature(r["q"][: a + 1]),
        reference_sha256=signature(seq.nominal[:a]),
        hold_pp_deg=float(np.rad2deg(np.ptp(r["q"][b - 600 : b, :22], axis=0)).max()),
        hold_force_N=float(np.mean(r["contacts"][a + 1500 : b, :6].sum(1))),
        release_inter_Ns=float(0.001 * r["inter"][b:].sum()),
        active_peak_Nm=seq.peak.tolist(),
        feed_clips=seq.feed_clips,
        **{
            k: x[k]
            for k in (
                "aligned",
                "retained",
                "support_peak_N",
                "final_normal_N",
                "min_normal_N",
                "drift_mm",
                "rotation_deg",
                "firmware_violations",
                "external",
                "actuator_replay_error_Nm",
                "saturated",
                "opened",
                "clear_ms",
            )
        },
    )
    if clearance is not None:
        from glove_accuracy import reference_model
        from glove_phase import DIGIT
        from spin import SPEED

        q = r["q"][:, :22]
        low, high = reference_model(True)[0].jnt_range[:22].T
        excess = np.maximum(low - q, q - high).max(axis=1).clip(min=0)
        result.update(
            fast=clearance,
            advances_deg=np.rad2deg(seq.advance).tolist(),
            held_sha256=signature(r["q"][: b + 1]),
            angles_sha256=[signature(r["command"][b:, DIGIT == j]) for j in range(5)],
            before_excess_deg=float(np.rad2deg(excess[: b + 1].max())),
            after_excess_deg=float(np.rad2deg(excess[b + 1 :].max())),
            when_ms=int(np.argmax(excess)) - b if np.any(excess > 0) else None,
            torque_step_Nm=float(abs(np.diff(r["tau"][b - 1 : b + 800], axis=0)).max()),
            speed_release_ratio=float((abs(r["vel"][b:]) / SPEED).max()),
            inter_after_400ms_N=float(r["inter"][b + 400 :].sum(1).max()),
        )
    if diagnose is not None:
        result.update(diagnose(c, x, r))
    if c.off:
        result["motor_peak_all_dark_Nm"] = x["motor_peak_all_dark_Nm"]
    return result


def main(o):
    folder = OUT / o.run / "reserve"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i, c in block("cylinder", o.n, o.seed):
        c = replace(c, duration=o.seconds, solver=o.solver)
        for kind in PLANTS:
            for percent in PERCENT:
                tasks.append((i, c, kind, percent))
        tasks.append((i, c, "active", 0))
    results = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for name, row in pool.imap_unordered(run, tasks):
            results[name] = row
            write_json(folder / (name + ".json"), row)
            print(
                len(results),
                len(tasks),
                name,
                row["retained"],
                row["aligned"],
                *[
                    round(row[k], 4)
                    for k in (
                        "static_cost_Nm2",
                        "final_normal_N",
                        "rotation_deg",
                        "drift_mm",
                        "travel_excess_deg",
                    )
                ],
                flush=True,
            )
    write_json(folder / "metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="reserve")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=60095417)
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--solver", choices=("native", "tangent"), default="native")
    opts = parser.parse_args()
    if min(opts.n, opts.jobs) < 1 or opts.seconds < 3:
        parser.error("Positive workers and count, at least three seconds")
    main(opts)
