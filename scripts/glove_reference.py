"""Blind evaluation of frozen hand controllers on inert outlined ballast.

Weights, poses, shapes and states below the actuator interface are scoring
inputs only. No gaze, human assistance, mount, new grip or controller tuning.
"""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from glove_bias191 import mechanics
from glove_contact import CUT, simulate
from glove_control import Glove
from glove_cross import digest
from glove_cycles import block
from glove_hold191 import (
    LIFT,
    METHODS,
    OUT,
    SEED,
    diagnostic,
    motion,
    settings,
    signature,
)
from glove_mixed import N
from glove_mixed_load import identify
from glove_model import write_json
from glove_reserve import FixedReserve
from glove_shapes import OUTLINES
from hand import ROOT

# The 865 mm, 3.0 kg baseline is also repeated in the original 191 study.
# Use it as a control for the updated rig. The second 171 mass is sensitivity
# only, not another confirmed specification.
LOADS = (
    ("short92", 700),
    ("short193", 700),
    ("rear05", 2200),
    ("compact171", 2800),
    ("compact171", 2100),
    ("long191", 3100),
    ("long191", 3000),
    ("qbz191", 3100),
    ("qbz191", 3000),
)
ARMS = (*METHODS, "high_cut")


class SupportCheck:
    """Observe any unintended bench or floor reaction directly on the hand."""

    def __init__(self, m, n):
        self.bench = m.body("bench").id
        gauge = m.body("gauge")
        self.load = gauge.id
        self.f = np.empty(6)
        self.observed = np.zeros(n)
        self.data = {
            "hand_bench": self.observed,
            "load_com": gauge.ipos.copy(),
            "inertia": gauge.inertia.copy(),
            "gross_mass": float(gauge.mass[0]),
        }
        assert m.neq == m.nsensor == 0 and m.nmocap == 1 and m.nq == 29
        assert np.isclose(np.linalg.norm(m.opt.gravity), 9.81, atol=1e-9, rtol=0)

    def inspect(self, m, d, i):
        if d.ncon == 0:
            return
        pair = m.geom_bodyid[d.contact.geom]
        for j, (a, b) in enumerate(pair):
            if self.load not in (a, b) and (self.bench in (a, b) or 0 in (a, b)):
                mj.mj_contactForce(m, d, j, self.f)
                self.observed[i] += self.f[0]


def cases(n=N, seed=SEED):
    for unit, spec in block("cylinder", n, seed):
        for shape, grams in LOADS:
            s = replace(spec, shape=shape, mass=grams * 0.001, radius=24.0)
            for method in ARMS:
                c, percent = settings(
                    s, "spring_cut" if method == "high_cut" else method
                )
                key = f"{shape}_{grams:04}_{unit:02}_{method}"
                yield key, unit, grams, method, c, percent


def plan(n=N, seed=SEED):
    sources = (
        "prop191",
        "shapes",
        "rig",
        "reference",
        "hold191",
        "bias191",
        "contact",
        "control",
        "phase",
        "reserve",
        "support",
        "servo",
        "mixed",
        "reopen",
        "cycles",
        "accuracy",
    )
    return {
        "seed": seed,
        "hands": n,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "cases": [x[0] for x in cases(n, seed)],
        "conditions": {
            f"{i:02}_{pct}": [identify(a) for a in mechanics(i, pct)]
            for i in range(n)
            for pct in (100, 250)
        },
        "scripts": {
            name: signature(ROOT / "scripts" / ("glove_" + name + ".py"))
            for name in sources
        },
    }


def trial(job, archive=None):
    key, u, grams, method, c, percent = job
    pct = 0 if c.system == "stock" else (250 if method == "high_cut" else 100)
    law, fit = mechanics(u, pct) if pct else (None, None)
    seq = FixedReserve(c, percent, False)
    if not c.off:
        seq.step_clearance = True
    meta, r = simulate(
        c,
        sequence=seq,
        record=SupportCheck,
        reference_law=fit,
        test_spring=Glove(law, viscous=1.0) if pct else None,
    )
    row = diagnostic(c, meta, r, archive)
    b = r["stop"]
    assert np.isclose(r["gross_mass"], c.mass, rtol=0, atol=1e-8)
    assert not c.off or not r["tau"][CUT:b].any()
    assert np.isclose(meta["weight_g"], grams, atol=1e-5, rtol=0)
    x = r["contacts"]
    initial, orientation = motion(r["q"][: b + 1], 0)
    at = row["release_ms"] if row["release_ms"] is not None else LIFT
    bench = float(np.max(r["hand_bench"][:b]))
    valid = row["legal_motion"] and bench <= 0.01
    row.update(
        {
            k: meta[k]
            for k in (
                "test",
                "external",
                "actuator_replay_error_Nm",
                "support_peak_N",
                "aligned",
                "retained",
                "drift_mm",
                "rotation_deg",
                "final_slope_mm_s",
                "firmware_violations",
                "opened",
                "clear_ms",
                "reopen_positive_work_J",
                "reopen_motor_peak_Nm",
                "reopen_torque_cost_Nm2",
                "reopen_all_max_abs_deg",
                "reopen_tail_pp_deg",
            )
        },
        key=key,
        unit=u,
        shape=c.shape,
        length=OUTLINES[c.shape].length,
        method=method,
        grams=grams,
        preload=pct,
        # Match the existing unframed signature from glove_reserve.collect.
        close_sha256=sha256(np.ascontiguousarray(r["q"][: CUT + 1])).hexdigest(),
        predrive_sha256=digest(r["tau"][:CUT]),
        static_cost_Nm2=float(sum(row["static_axis_Nm2"])),
        hold_force_N=float(np.sum(row["hand_normal_N"])),
        hand_bench_N=bench,
        bench_after_lift_N=float(np.max(x[at:b, 12])),
        floor_after_lift_N=float(np.max(x[at:b, 13])),
        prior_mm=float(initial[at]),
        prior_deg=float(orientation[at]),
        from_start_mm=float(initial.max()),
        from_start_deg=float(orientation.max()),
        end_mm=float(initial[-1]),
        end_deg=float(orientation[-1]),
        com_mm=(r["load_com"] * 1000).tolist(),
        inertia_kg_m2=r["inertia"].tolist(),
        success=bool(row["pose"] and valid),
        tight=bool(
            row["pose"] and valid and row["lift_mm"] <= 5 and row["lift_deg"] <= 5
        ),
        from_start=bool(
            row["held"] and valid and initial.max() <= 10 and orientation.max() <= 10
        ),
        cut_aligned=bool(row["held"] and valid and meta["aligned"]),
    )
    return row


def run(item):
    folder, record, job = item
    key, u, *_ = job
    path = folder / (key + ".json")
    archive = path.with_suffix(".npz") if u < record else None
    if path.is_file() and (not archive or archive.is_file()):
        row = json.loads(path.read_text())
        if archive and row["archive_sha256"] != signature(archive):
            raise ValueError("Capture corrupted")
    else:
        row = trial(job, archive)
        temp = path.with_suffix(".partial")
        write_json(temp, row)
        temp.replace(path)
    return (
        key,
        row["held"],
        row["success"],
        row["from_start"],
        round(row["hand_bench_N"], 3),
        round(row["lift_deg"], 2),
    )


def main(o):
    if not 1 <= o.units <= N or not 0 <= o.record <= o.units:
        raise ValueError("Invalid hand count")
    folder = o.out / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    protocol = o.out / "protocol.json"
    manifest = plan(o.units, o.seed)
    if protocol.is_file():
        if json.loads(protocol.read_text()) != manifest:
            raise ValueError("Changed experiment. Use a new output folder.")
    else:
        write_json(protocol, manifest)
    print(len(manifest["cases"]), signature(protocol), flush=True)
    if o.plan:
        return
    start = monotonic()
    with get_context("spawn").Pool(o.jobs) as pool:
        items = [(folder, o.record, job) for job in cases(o.units, o.seed)]
        for i, val in enumerate(pool.imap(run, items), 1):
            print(i, *val, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT / "reference")
    p.add_argument("--units", type=int, default=N)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--record", type=int, default=1)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--plan", action="store_true")
    main(p.parse_args())
