"""Follow each calibrated mixed hand from pickup to release with independent object draws."""

import argparse
import json
from dataclasses import asdict, replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import readings
from glove_contact import CUT, REOPEN, rotation_error
from glove_control import Glove
from glove_cross import digest
from glove_cycles import block
from glove_isolation import OUT
from glove_mixed import N, controller, mixed_hand
from glove_model import write_json
from glove_reopen import conditions
from glove_reserve import collect
from glove_settle import Terminal, measurements

DEST = OUT / "mixed_load"
SEED = 41682035
MODES = ("stock", "nominal", "memory", "chosen", "sudden", "fade")


def identify(law):
    if law is None:
        return None
    return digest(law["Nm"], law["plateau"], law["width"], law["Ns"], law["initial"])


def observe(c, x, r):
    row = measurements(c, x, r)
    stop = r["stop"]
    end = stop + c.ramp_ms + c.lead_ms + REOPEN
    w = slice(end - 800, end)
    err = np.rad2deg(r["q"][w, :22] - r["ref"][w])
    row.update(
        late_motion_rms_deg=float(np.sqrt(np.mean(err**2))),
        late_motion_peak_deg=float(abs(err).max()),
        late_load_N=float(r["contacts"][w, :6].sum(1).max()),
        late_inter_N=float(r["inter"][w].sum(1).max()),
        late_self_N=float(r["contacts"][w, 11].max()),
        pre_trim_rms_deg=float(
            np.sqrt(
                np.mean(
                    np.rad2deg(r["q"][end : end + 180, :22] - r["ref"][end : end + 180])
                    ** 2
                )
            )
        ),
        noise_sha256=digest(readings(c.readings, stop)),
        estimate_ms=c.readings.estimate_ms,
    )
    return row


def checkpoints(c, x, r):
    item = observe(c, x, r)
    q = r["q"][CUT : r["stop"] + 1, 22:]
    dist = np.linalg.norm(q[:, :3] - q[0, :3], axis=1) * 1000
    theta = rotation_error(q[:, 3:], q[0, 3:])
    cross = np.flatnonzero(theta > 10.0)
    item.update(
        first_orientation_ms=int(cross[0]) if len(cross) else None,
        angle_ms=int(theta.argmax()),
        points=[
            {
                "t_s": s,
                "angle_deg": float(theta[s * 1000]),
                "drift_mm": float(dist[s * 1000]),
            }
            for s in (0, 1, 5, 10, 20, 25, 30)
        ],
    )
    return item


def run(job, *, diagnose=observe, restore_plan=None):
    i, spec, method = job
    unit = i % N
    hold = method if method in ("sudden", "fade") else "powered"
    plain = method == "stock"
    source = conditions(spec, hold, 100, False)
    c = Terminal(**asdict(source), stop_settle=None if plain else "local")
    c = replace(
        c,
        spring=1.0,
        scatter=0.0,
        viscous=0.0,
        thumb=1.0,
        ratios=None,
        springs=not plain,
        system="stock" if plain else "spiral",
        end_stops=not plain,
    )
    law = None if plain else mixed_hand(unit)
    model = (
        None if plain else controller(unit, method if hold == "powered" else "chosen")
    )
    x = collect(
        c,
        "stock" if plain else "fitted",
        50 if plain else 0,
        clearance=None if c.off else True,
        diagnose=diagnose,
        restore_plan=restore_plan,
        reference_law=model,
        test_spring=None if plain else Glove(law, viscous=1.0),
    )
    x.update(
        index=i,
        unit=unit,
        mode=method,
        unit_sha256=identify(law),
        controller_sha256=identify(model),
    )
    return f"{i:03}_{method}", x


def confirm(obj):
    c, method, solver = obj
    key, x = run((62, replace(c, solver=solver), method), diagnose=checkpoints)
    if solver == "native":
        original = json.loads((DEST / (key + ".json")).read_text())
        if any(v != x[k] for k, v in original.items()):
            raise ValueError("Original incident changed")
    return method + "_" + solver, x


def review(jobs):
    c = dict(block("cylinder", 72, SEED))[62]
    tests = [
        (c, method, solver)
        for method in ("chosen", "sudden", "fade")
        for solver in ("native", "tangent")
    ]
    with get_context("spawn").Pool(jobs) as pool:
        rows = dict(pool.imap(confirm, tests))
    for k, v in rows.items():
        print(k, v["first_orientation_ms"], v["rotation_deg"], v["hold_Nm2s"])
    write_json(DEST / "incident.json", rows)


def release_timing(c, x, r):
    if not c.off or c.ramp_ms != 400:
        raise ValueError("Measure the original 400 ms power restore")
    row = observe(c, x, r)
    b = r["stop"]
    first = b + c.ramp_ms
    force = r["inter"].sum(1)
    crossed = np.flatnonzero(force[b:] > 0.1)
    post = r["inter"][b:]
    last_load = b + int(x["clear_ms"])
    row["inter_timing"] = {
        "before_restore_N": float(force[b - 1]),
        "restore_peak_N": float(force[b:first].max()),
        "stroke_peak_N": float(force[first:].max()),
        "clear_peak_N": float(force[last_load:].max(initial=0.0)),
        "first_gt_ms": int(crossed[0]) if len(crossed) else None,
        "last_gt_ms": int(crossed[-1]) if len(crossed) else None,
        "duration_gt_ms": len(crossed),
        "before_restore_ms": int(np.count_nonzero(force[CUT:b] > 0.1)),
        "dark_peak_N": float(force[CUT:b].max()),
        "onset_dark_ms": int(np.argmax(force[CUT:b] > 0.1))
        if np.any(force[CUT:b] > 0.1)
        else None,
        **{
            k: float(v)
            for k, v in zip(
                (
                    "thumb_index_N",
                    "thumb_middle_N",
                    "thumb_ring_N",
                    "thumb_small_N",
                    "other_pairs_N",
                ),
                post.max(0),
                strict=True,
            )
        },
    }
    return row


def inspect_restore(job):
    k, v = run(job, diagnose=release_timing)
    details = v.pop("inter_timing")
    if v != json.loads((DEST / (k + ".json")).read_text()):
        raise ValueError(f"Mismatch in {k}")
    return {
        "index": v["index"],
        "unit": v["unit"],
        "mode": v["mode"],
        "posture_sha256": v["posture_sha256"],
        "command_sha256": v["command_sha256"],
        "release_drive_sha256": v["release_drive_sha256"],
        "clear_ms": v["clear_ms"],
        **details,
    }


def examine(jobs):
    tasks = [
        (i, c, mode)
        for i, c in block("cylinder", 72, SEED)
        for mode in ("sudden", "fade")
    ]
    data = []
    with get_context("spawn").Pool(jobs) as pool:
        for row in pool.imap(inspect_restore, tasks):
            print(
                row["index"],
                row["mode"],
                row["last_gt_ms"],
                row["stroke_peak_N"],
                row["clear_peak_N"],
                flush=True,
            )
            data.append(row)
    write_json(DEST / "restore.json", data)


def main(jobs):
    tasks = [
        (i, c, method) for i, c in block("cylinder", N * 4, SEED) for method in MODES
    ]
    trials = {}
    with get_context("spawn").Pool(jobs) as pool:
        for key, x in pool.imap_unordered(run, tasks):
            trials[key] = x
            write_json(DEST / (key + ".json"), x)
            print(
                len(trials),
                key,
                x["retained"],
                x["aligned"],
                x["released"],
                *[
                    round(x[k], 6)
                    for k in (
                        "static_cost_Nm2",
                        "cycle_Nm2s",
                        "opening_rms_deg",
                        "late_motion_rms_deg",
                        "reopen_max_abs_deg",
                        "travel_excess_deg",
                    )
                ],
                flush=True,
            )
    if len(trials) != 432:
        raise ValueError("Missing mixed-hand load trials")
    write_json(DEST / "metrics.json", dict(sorted(trials.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true")
    mode.add_argument("--restore", action="store_true")
    args = p.parse_args()
    (review if args.review else examine if args.restore else main)(args.jobs)
