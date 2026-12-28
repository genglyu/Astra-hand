"""Measure empty-hand reopening independently of whether a payload fell or hung up."""

import argparse
import json
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
from glove_bias191 import LEVELS, SEED, mechanics
from glove_contact import CUT, simulate
from glove_control import Glove
from glove_cycles import block
from glove_hold191 import OUT, settings, signature
from glove_mixed import N
from glove_model import write_json
from glove_phase import Sequence
from spin import SPEED

TERMINAL = 600


def opening(item):
    u, spec, pct = item
    c, _ = settings(spec, "spring_cut" if pct else "stock_cut")
    c = replace(c, shape="empty", init="extended", duration=2.0)
    law, fit = mechanics(u, pct) if pct else (None, None)
    x, r = simulate(
        c,
        sequence=Sequence(True, c.close, c.release),
        reference_law=fit,
        test_spring=Glove(law, viscous=1.0) if pct else None,
    )
    b = r["stop"]
    assert b == 4700 and x["external"] == 0 and x["actuator_replay_error_Nm"] < 1e-10
    assert not r["tau"][CUT:b].any()
    tau = r["tau"][b:]
    error = np.rad2deg(r["q"][b:-1, :22] - r["ref"][b:])
    end = error[-TERMINAL:]
    z = np.ptp(end, axis=0)
    drift = np.abs(end).max(axis=0)
    sat = (abs(tau) >= r["limit"] - 1e-6).any(axis=1)
    speed = np.max(abs(r["vel"][b:]) / SPEED)
    # No object to release. Do not use a lack of external contacts to score
    # empty-hand opening. Score tracking and residual oscillation of all axes.
    return {
        "unit": u,
        "pct": pct,
        "seed": c.seed,
        "end_error_deg": float(drift.max()),
        "end_pp_deg": float(z.max()),
        "end_pp_axis": int(np.argmax(z)),
        "end_tau_pp_Nm": float(np.ptp(tau[-TERMINAL:], axis=0).max()),
        "tail_cost_Nm2": float(np.square(tau[-TERMINAL:]).sum(1).mean()),
        "work_J": x["reopen_positive_work_J"],
        "saturated_ms": int(sat.sum()),
        "max_speed_ratio": float(speed),
        "peak_Nm": float(abs(tau).max()),
        "fist_contact_N": x["final_normal_N"],
        "command_errors": x["firmware_violations"],
        "tracks": bool(
            drift.max() <= 0.2
            and z.max() <= 0.1
            and speed <= 1
            and not sat.any()
            and x["firmware_violations"] == 0
        ),
    }


def main(o):
    items = [
        (unit, c, pct)
        for unit, c in block("cylinder", o.units, o.seed)
        for pct in (0, *LEVELS)
    ]
    plan = {
        "units": o.units,
        "seed": o.seed,
        "levels": [0, *LEVELS],
        "version": mj.__version__,
        "code": signature(Path(__file__)),
    }
    if o.file.exists():
        data = json.loads(o.file.read_text())
        if data["plan"] != plan:
            raise ValueError("Different plan")
    o.file.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(o.jobs) as pool:
        rows = []
        for x in pool.imap(opening, items):
            print(
                x["unit"],
                x["pct"],
                x["tracks"],
                x["end_error_deg"],
                x["work_J"],
                flush=True,
            )
            rows.append(x)
    write_json(o.file, {"plan": plan, "rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--units", type=int, default=N)
    p.add_argument("--file", type=Path, default=OUT / "empty.json")
    p.add_argument("--jobs", type=int, default=2)
    main(p.parse_args())
