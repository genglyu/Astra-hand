"""Compare a target-angle stop lookup during release, with identical prior motion."""

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context

import numpy as np
from glove_balance import weights
from glove_buffer import Hardware, measurements
from glove_contact import CUT
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_reserve import collect


@dataclass(frozen=True)
class Reopen(Hardware):
    end_stops: bool = True
    stop_scale: float = 1.0
    stop_compensation: bool = False


def metrics(c, x, r):
    b = r["stop"]
    u = measurements(c, x, r)
    joint_error = np.rad2deg(r["q"][-601:-1, :22] - r["ref"][-600:])
    peak = abs(joint_error).max(0)
    diff = abs(np.diff(r["tau"][b - 1 : b + 800], axis=0))
    u.update(
        posture_sha256=hashlib.sha256(r["q"][: b + 1]).hexdigest(),
        drive_sha256=hashlib.sha256(r["tau"][:b]).hexdigest(),
        first_step_Nm=float(diff[0].max()),
        torque_step_Nm=float(diff.max()),
        terminal_axis=int(peak.argmax()),
        terminal_deg=peak.tolist(),
        hold_peak_torque_Nm=x["motor_peak_hold_Nm"],
        depth_prop_mm=x["depth_prop_mm"],
        depth_self_mm=x["depth_self_mm"],
        entry_error_deg=x["stroke_peak_22_deg"],
        opening_rms_deg=x["stroke_rms_22_deg"],
        first_clear_ms=x["clear_ms"],
        normal_release_N=float(max(r["contacts"][b:, :6].sum(1))),
        off_peak_Nm=float(abs(r["tau"][CUT:b]).max()) if c.off else None,
    )
    return u


def conditions(c, mode, pct, compensate):
    item = Reopen(
        **asdict(c),
        thumb=0.5,
        springs=True,
        ratios=weights(),
        stop_scale=pct / 100,
        stop_compensation=compensate,
    )
    off = mode != "powered"
    item = replace(
        item,
        system="spiral",
        mode="soft_cut" if off else "powered",
        duration=30,
        close="guard",
        release="recover",
        damper=1.0,
        feedback_ms=230,
        blend_ms=150,
        fade_ms=520 if mode == "fade" else 0,
        control="capped",
    )
    return item


def run(task):
    i, c, mode, pct, compensate = task
    item = conditions(c, mode, pct, compensate)
    r = collect(
        item, "fitted", 0, clearance=None if item.off else True, diagnose=metrics
    )
    return f"{i:03}_{mode}_{pct}_{int(compensate)}", r


def main(args):
    out = OUT / "buffer/reopen"
    tasks = [
        (i, c, mode, pct, compensate)
        for i, c in block("cylinder", 16, 23081462)
        for mode in ("powered", "fade", "sudden")
        for pct in (80, 100, 120)
        for compensate in (False, True)
    ]
    trials = {}
    with get_context("spawn").Pool(args.jobs) as pool:
        for key, v in pool.imap_unordered(run, tasks):
            other = key[:-1] + str(1 - int(key[-1]))
            if other in trials and any(
                v[k] != trials[other][k] for k in ("posture_sha256", "drive_sha256")
            ):
                raise ValueError(f"Power or pose before release changed on {key}")
            write_json(out / (key + ".json"), v)
            trials[key] = v
            print(
                len(trials),
                key,
                v["retained"],
                v["opened"],
                v["terminal_axis"],
                *[
                    round(v[k], 5)
                    for k in (
                        "reopen_max_abs_deg",
                        "reopen_max_pp_deg",
                        "travel_excess_deg",
                        "torque_step_Nm",
                    )
                ],
                flush=True,
            )
    write_json(out / "metrics.json", dict(sorted(trials.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    main(p.parse_args())
