"""Does a change of closing preload affect slip or initial reorientation?

Factor applies only to the rated residual term of the twelve flexion
springs. The complete moment curves are shifted before the pregrasp.
Every assembly keeps its parameters and memory through the entire trial.
"""

import argparse
import json
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from glove_balance import absolute
from glove_contact import CUT
from glove_control import Glove
from glove_cross import digest
from glove_cycles import block
from glove_hold191 import OUT, device, diagnostic, motion, settings, signature
from glove_hysteresis import FLEX
from glove_mixed import N
from glove_mixed_load import identify
from glove_model import write_json
from glove_prop191 import PROFILE
from glove_reserve import collect
from glove_torsion import ASSISTED, TAU
from hand import ROOT
from spin import SPEED

SEED = 93356142
LEVELS = (50, 100, 150, 200, 250)
GRAMS = (180, 450, 1000, 3000)
RATED = np.where(FLEX, TAU * np.asarray(absolute()), 0.0)
AXES = ASSISTED[FLEX]
assert len(AXES) == 12 and not np.intersect1d(AXES, [5, 6, 7, 8]).size


def shifted(law, pct):
    """Add the same design offset to the unit and its independently obtained fit."""
    if pct == 100:
        return law
    if not 50 <= pct <= 250 or not np.array_equal(law["joints"], ASSISTED):
        raise ValueError("Invalid residual load preset")
    dq = law["dq"]
    q = law["q0"] + np.arange(law["Nm"].shape[1]) * dq
    increment = (pct * 0.01 - 1.0) * RATED
    force = law["Nm"] + increment[:, None]
    energy = law["J"] - increment[:, None] * q
    energy[FLEX] -= energy[FLEX].min(1, keepdims=True)
    return {**law, "Nm": force, "J": energy}


def mechanics(unit, pct):
    law, fit = device(unit)
    return shifted(law, pct), shifted(fit, pct)


def analysis(c, meta, r, archive):
    x = diagnostic(c, meta, r, archive)
    b = r["stop"]
    q = r["q"][: b + 1]
    step = 1000
    d, ang = motion(q, CUT)
    late, late_angle = motion(q, CUT + step)
    contacts = r["contacts"][CUT:b, :6]
    normal = contacts.sum(1)
    effort = r["tau"]
    z = effort[b:]
    work = np.maximum(z * np.diff(r["q"][b:, :22], axis=0), 0)
    passive = r["passive"]
    assert not effort[CUT:b].any()
    assert not np.any(passive[:, np.setdiff1d(np.arange(22), ASSISTED)])
    # All readings are diagnostics after the run. In particular, the total
    # compressive load can increase while the gravitational moment wins.
    x.update(
        zero_drive_peak=float(np.max(np.abs(effort[CUT:b]))),
        preload_Nm=float(passive[CUT, AXES].sum()),
        early_deg=float(ang[: step + 1].max()),
        early_mm=float(d[: step + 1].max()),
        at_100ms_deg=float(ang[100]),
        at_1s_deg=float(ang[step]),
        off_to_end_deg=float(ang[-1]),
        off_max_deg=float(ang.max()),
        off_max_mm=float(d.max()),
        late_deg=float(late_angle.max()),
        late_mm=float(late.max()),
        stable_after_1s=bool(
            meta["retained"] and late.max() <= 10 and late_angle.max() <= 10
        ),
        normal_1s_N=float(normal[:step].mean()),
        normal_late_N=float(normal[step:].mean()),
        peak_normal_N=float(normal.max()),
        open_work_J=float(work.sum()),
        open_sat_ms=int((np.abs(z) >= r["limit"] - 1e-6).any(axis=1).sum()),
        close_sat_ms=int((np.abs(effort[:CUT]) >= r["limit"] - 1e-6).any(axis=1).sum()),
        hold_peak_speed_ratio=float(np.max(abs(r["vel"][CUT:b]) / SPEED)),
        open_peak_speed_ratio=float(np.max(abs(r["vel"][b:]) / SPEED)),
        open_peak_Nm=float(np.max(np.abs(z))),
        open_tail_Nm2=float(np.mean((z[-600:] ** 2).sum(1))),
        initial_finger_rad=q[CUT, :22].tolist(),
        at_cut=q[CUT, 22:].tolist(),
        finger_sha256=digest(q[: CUT + 1, :22]),
        wrench_steps=[
            [k, float(d[k]), float(ang[k]), float(normal[min(k, len(normal) - 1)])]
            for k in (
                0,
                10,
                20,
                50,
                100,
                250,
                500,
                1000,
                2000,
                5000,
                10000,
                20000,
                30000,
            )
        ],
    )
    return x


def one(item, archive=None):
    unit, spec, grams, pct, shape, fade = item
    c, _ = settings(
        replace(spec, shape=shape, mass=grams * 0.001, radius=24.0), "spring_cut"
    )
    c = replace(c, fade_ms=fade)
    law, fit = mechanics(unit, pct)
    label = key(item)
    result = collect(
        c,
        "fitted",
        0,
        diagnose=lambda config, meta, trace: analysis(config, meta, trace, archive),
        reference_law=fit,
        test_spring=Glove(law, viscous=1.0),
    )
    result.update(
        key=label,
        unit=unit,
        pct=pct,
        grams=grams,
        shape=shape,
        fade_ms=fade,
        unit_sha256=identify(law),
        controller_sha256=identify(fit),
        full=bool(result["pose"] and result["legal_motion"]),
        dark=bool(result["aligned"] and result["legal_motion"] and result["held"]),
    )
    return result


def key(item):
    unit, spec, grams, pct, shape, fade = item
    return f"{shape}_{grams:04}_{unit:02}_p{pct:03}_r{fade:03}_{spec.solver}"


def cases(n=N, seed=SEED, sets=("main", "contact", "fade")):
    for i, spec in block("cylinder", n, seed):
        for mass in GRAMS:
            if "main" in sets:
                for pct in LEVELS:
                    yield (i, spec, mass, pct, PROFILE, 0)
            if "contact" in sets:
                for pct in (100, 200, 250):
                    yield (i, replace(spec, solver="tangent"), mass, pct, PROFILE, 0)
            if "fade" in sets and mass <= 450:
                for pct in (100, 200):
                    yield (i, spec, mass, pct, PROFILE, 520)


def plan(n=N, seed=SEED, sets=("main", "contact", "fade")):
    return {
        "units": n,
        "seed": seed,
        "sets": list(sets),
        "axes": AXES.tolist(),
        "steps_per_second": 1000,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "tests": [key(x) for x in cases(n, seed, sets)],
        "modules": {
            name: signature(ROOT / "scripts" / ("glove_" + name + ".py"))
            for name in (
                "hold191",
                "prop191",
                "rig",
                "bias191",
                "contact",
                "control",
                "phase",
                "servo",
                "support",
                "reserve",
                "mixed",
                "hysteresis",
            )
        },
        "inputs": {
            f"{unit:02}_{pct:03}": [identify(x) for x in mechanics(unit, pct)]
            for unit in range(n)
            for pct in LEVELS
        },
    }


def evaluate(job):
    folder, record, item = job
    target = folder / (key(item) + ".json")
    tape = target.with_suffix(".npz") if item[0] < record else None
    if target.exists() and (tape is None or tape.exists()):
        r = json.loads(target.read_text())
    else:
        r = one(item, tape)
        temp = target.with_suffix(".partial")
        write_json(temp, r)
        temp.replace(target)
    return (
        r["key"],
        r["held"],
        r["full"],
        r["dark"],
        round(r["early_deg"], 3),
        round(r["late_deg"], 3),
        round(r["normal_late_N"], 3),
    )


def main(o):
    if not 0 <= o.record <= o.units <= N or not o.units:
        raise ValueError("Invalid sample count")
    protocol = plan(o.units, o.seed, o.sets)
    path = o.out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Different series. Use a new output folder.")
    write_json(path, protocol)
    dst = o.out / "trials"
    dst.mkdir(exist_ok=True)
    tasks = [(dst, o.record, item) for item in cases(o.units, o.seed, o.sets)]
    assert len(set(protocol["tests"])) == len(tasks)
    print(len(tasks), "episodes", signature(path), flush=True)
    if o.plan:
        return
    t = monotonic()
    with get_context("spawn").Pool(o.jobs) as pool:
        for i, res in enumerate(pool.imap_unordered(evaluate, tasks), 1):
            print(i, *res, round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, default=N)
    parser.add_argument("--record", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=OUT / "bias")
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=("main", "contact", "fade"),
        default=["main", "contact", "fade"],
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--plan", action="store_true")
    main(parser.parse_args())
