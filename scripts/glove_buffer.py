"""Passive local buffer at the unpowered fifth metacarpal. No active stop feedback."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import reference_model
from glove_balance import Sized, weights
from glove_contact import CUT
from glove_cycles import block
from glove_hysteresis import StopBuffer
from glove_isolation import OUT
from glove_model import write_json
from glove_reserve import collect


@dataclass(frozen=True)
class Hardware(Sized):
    buffer: bool = False


def measurements(c, x, r):
    j = StopBuffer.axis
    q = r["q"][:, :22]
    limits = reference_model(True)[0].jnt_range[:22]
    gap = q[:, j] - limits[j, 0]
    effort = r["passive"][:, j]
    z = (1 - gap[:-1] / StopBuffer.travel).clip(0, 1)
    expected = (
        StopBuffer.moment * z * z * (3 - 2 * z) if c.buffer else np.zeros_like(effort)
    )
    if getattr(c, "end_stops", False):
        factor = getattr(c, "stop_scale", 1.0)
        z = (1 - gap[:-1] / (factor * StopBuffer.travel)).clip(0, 1)
        upper = limits[j, 1] - q[:-1, j]
        other = (1 - upper / (factor * StopBuffer.travel)).clip(0, 1)
        cap = min(0.13, 0.5 * r["limit"][j]) * factor
        expected = cap * (z * z * (3 - 2 * z) - other * other * (3 - 2 * other))
    # Simulator reads the pre-integration configuration at each 1 ms step.
    np.testing.assert_allclose(effort, expected, rtol=0, atol=1e-12)
    b = r["stop"]
    out = {
        "buffer_peak_Nm": float(abs(effort).max()),
        "contact_ms": int(np.count_nonzero(effort)),
        "min_gap_deg": float(np.rad2deg(gap.min())),
        "motion_deg": float(np.rad2deg(gap.max() - gap.min())),
        "normal_while_holding": x["normal_by_digit_N"],
        "incline_deg": x["inclination_deg"],
        "release_inter_peak_N": float(r["inter"][b:].sum(axis=1).max()),
    }
    excess = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(min=0)
    for name, sl in (
        ("close", slice(None, CUT)),
        ("hold", slice(CUT, b)),
        ("release", slice(b, None)),
    ):
        out[name + "_excess_deg"] = float(np.rad2deg(excess[sl].max()))
    return out


def run(task):
    folder, i, c, mode, buffer = task
    c = Hardware(**asdict(c), thumb=0.5, springs=True, ratios=weights(), buffer=buffer)
    incident = mode != "powered"
    c = replace(
        c,
        system="spiral",
        mode="soft_cut" if incident else "powered",
        control="capped",
        duration=30,
        fade_ms=520 if mode == "fade" else 0,
        close="guard",
        release="recover",
        damper=1.0,
        feedback_ms=230,
        blend_ms=150,
    )
    name = f"{i:03}_{mode}_{int(buffer)}"

    def inspect(case, x, r):
        if i == 0 or (folder.name == "pilot" and i == 12):
            j = StopBuffer.axis
            np.savez_compressed(
                folder / (name + ".npz"),
                q=r["q"][:-1, j],
                vel=r["vel"][:, j],
                motor=r["tau"][:, j],
                pad=r["passive"][:, j],
                stop=r["stops"][:, j],
                hand=r["contacts"][:, :6].sum(axis=1),
                object_q=r["q"][:-1, 22:],
            )
        return measurements(case, x, r)

    row = collect(c, "fitted", 0, clearance=not incident, diagnose=inspect)
    return name, row


def main(opt):
    pilot = opt.phase == "pilot"
    where = OUT / "buffer" / opt.phase
    where.mkdir(parents=True, exist_ok=True)
    modes = ["fade"] if pilot else ["powered", "fade", "sudden"]
    tasks = [
        (where, i, c, mode, pad)
        for i, c in block(
            "cylinder", 16 if pilot else 48, 80541261 if pilot else 50731798
        )
        for mode in modes
        for pad in (False, True)
    ]
    results = {}
    if pilot:
        prior = json.loads((OUT / "fit/off/metrics.json").read_text())
    with get_context("spawn").Pool(opt.jobs) as pool:
        for name, x in pool.imap_unordered(run, tasks):
            if pilot and name.endswith("_0"):
                old = prior[name[:3] + "_fitted"]
                again = json.loads(json.dumps(x))
                del again["test"]["buffer"]
                if any(again[k] != v for k, v in old.items()):
                    raise ValueError(f"Failed to reproduce baseline for {name}")
            results[name] = x
            write_json(where / (name + ".json"), x)
            print(
                len(results),
                len(tasks),
                name,
                x["retained"],
                x["aligned"],
                *[
                    round(x[k], 5)
                    for k in (
                        "buffer_peak_Nm",
                        "min_gap_deg",
                        "travel_excess_deg",
                        "rotation_deg",
                        "drift_mm",
                        "static_cost_Nm2",
                    )
                ],
                flush=True,
            )
    write_json(where / "metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("pilot", "confirm"))
    p.add_argument("--jobs", type=int, default=3)
    main(p.parse_args())
