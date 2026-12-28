"""Independent thumb stiffness ablation with unchanged finger damping.

No access to loads or contact signals from the control law. Each variant
uses the same open, close and hold references. Only the calibrated thumb
spring and slider strengths change. Keep the stock hand as a separate arm.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from time import monotonic

import numpy as np
from glove_accuracy import reference_model
from glove_contact import CUT
from glove_cycles import Cycle, block
from glove_isolation import OUT
from glove_model import write_json
from glove_support import execute
from spin import HIGH, LOW, SPEED


@dataclass(frozen=True)
class Sample(Cycle):
    thumb: float = 1.0


def summarize(result, r):
    """Integrate on the actual physical clock, including opening and settling."""
    a, b = CUT, int(r["stop"])
    tau = r["tau"]
    q = r["q"][:, :22]
    costs = (tau**2).sum(axis=1)
    thumb = np.sum(tau[:, :5] ** 2, axis=1)
    hold = slice(a + 1500, b)
    tail = slice(-600, None)
    model_delta = np.maximum(LOW - q, q - HIGH)
    # The conservative command window can be narrower than joint travel.
    # Check both independently without changing any simulated constraints.
    limits = reference_model(True)[0].jnt_range[:22]
    travel = np.maximum(limits[:, 0] - q, q - limits[:, 1])
    err = np.rad2deg(q[:-1][tail] - r["ref"][tail])
    normal = r["contacts"][:, :6].sum(axis=1)
    np.testing.assert_allclose(
        costs[hold].mean(), result["static_cost_Nm2"], atol=1e-12
    )
    np.testing.assert_allclose(
        thumb[hold].mean(), np.sum(np.square(result["motor_rms_Nm"][:5])), atol=1e-12
    )
    return {
        "thumb_static_Nm2": float(thumb[hold].mean()),
        "largest_rms_Nm": float(max(result["motor_rms_Nm"])),
        "max_joint": int(np.argmax(result["motor_rms_Nm"])),
        "close_Nm2s": float(costs[:a].sum() * 0.001),
        "hold_Nm2s": float(costs[a:b].sum() * 0.001),
        "reopen_Nm2s": float(costs[b:].sum() * 0.001),
        "cycle_Nm2s": float(costs.sum() * 0.001),
        "thumb_cycle_Nm2s": float(thumb.sum() * 0.001),
        "active_work_J": float(np.maximum(tau * np.diff(q, axis=0), 0).sum()),
        "duration_s": len(costs) * 0.001,
        "peak_speed_ratio": float((abs(r["vel"]) / SPEED).max()),
        "peak_effort_ratio": float((abs(tau) / r["limit"]).max()),
        "joint_stop_Nm": float(r["stops"].max()),
        "travel_excess_deg": float(np.rad2deg(travel.max(initial=0))),
        "travel_axis": int(travel.max(0).argmax()) if travel.max() > 0 else -1,
        "excess_angle_deg": float(np.rad2deg(model_delta.max(initial=0))),
        "released": bool(normal[tail].max() <= 0.02),
        "reopen_max_abs_deg": float(abs(err).max()),
        "reopen_max_pp_deg": float(np.ptp(err, axis=0).max()),
    }


def process(job):
    name, c, p = job
    result, r = execute(c, p, timed=True)
    result.update(summarize(result, r))
    return name, result


def run(opts):
    folder = OUT / opts.run / "support"
    folder.mkdir(exist_ok=True, parents=True)
    tasks = []
    for i, c in block("cylinder", opts.n, opts.seed):
        trial = Sample(
            **asdict(
                replace(
                    c, control="balanced", duration=opts.seconds, solver=opts.solver
                )
            )
        )
        tasks.append((f"{i:03}_stock", trial, "stock"))
        for percentage in opts.thumb:
            for p in opts.policies:
                tasks.append(
                    (
                        f"{i:03}_{p}{percentage:03}",
                        replace(trial, thumb=percentage / 100),
                        p,
                    )
                )
    data = {}
    start = monotonic()
    with get_context("spawn").Pool(opts.jobs) as pool:
        for name, row in pool.imap_unordered(process, tasks):
            write_json(folder / (name + ".json"), row)
            data[name] = row
            print(
                len(data),
                len(tasks),
                name,
                row["retained"],
                row["aligned"],
                round(row["thumb_static_Nm2"], 5),
                round(row["static_cost_Nm2"], 5),
                round(row["cycle_Nm2s"], 3),
                round(monotonic() - start, 1),
                flush=True,
            )
    write_json(folder / "metrics.json", dict(sorted(data.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=25130672)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--run", default="thumb")
    parser.add_argument("--solver", choices=("native", "tangent"), default="native")
    parser.add_argument(
        "--policies",
        choices=("transfer", "brace", "off"),
        nargs="+",
        default=("transfer", "brace", "off"),
    )
    parser.add_argument("--thumb", type=int, nargs="+", default=(0, 50, 100))
    options = parser.parse_args()
    if (
        options.n < 1
        or options.seconds < 3
        or not all(0 <= f <= 100 for f in options.thumb)
    ):
        parser.error(
            "Provide at least one sample, three seconds, and percentages in [0,100]."
        )
    run(options)
