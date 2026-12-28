"""Continuous two-minute holds. Score every millisecond before each checkpoint."""

import argparse
from dataclasses import asdict, replace
from multiprocessing import get_context

import numpy as np
from glove_balance import weights
from glove_buffer import Hardware, measurements
from glove_contact import CUT, rotation_error
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_reserve import collect


def first_ms(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def assess(c, x, r):
    a, b = CUT, r["stop"]
    q = r["q"][a : b + 1, 22:]
    mm = 1000 * np.linalg.norm(q[:, :3] - q[0, :3], axis=1)
    deg = rotation_error(q[:, 3:], q[0, 3:])
    normal = r["contacts"][a:b, :6].sum(1)
    support = r["contacts"][a:b, 6]
    out = measurements(c, x, r)
    out.update(
        first_position_ms=first_ms(mm > 10.0),
        first_orientation_ms=first_ms(deg > 10.0),
        first_support_ms=first_ms(support > 0.01),
        first_lost_contact_ms=first_ms(normal <= 1),
        final_slope_mm_s=x["final_slope_mm_s"],
        checkpoints={},
    )
    for s in (30, 60, 90, 120):
        end = 1000 * s
        drift = float(mm[: end + 1].max())
        angle = float(deg[: end + 1].max())
        force = float(normal[:end].min())
        peak = float(support[:end].max())
        retained = peak <= 0.01 and drift < 35.0 and force > 1
        out["checkpoints"][str(s)] = {
            "drift_mm": drift,
            "rotation_deg": angle,
            "min_normal_N": force,
            "support_peak_N": peak,
            "retained": retained,
            "aligned": retained and drift <= 10 and angle <= 10,
            "static_cost_Nm2": float(
                np.mean((r["tau"][a + 1500 : a + end] ** 2).sum(1))
            ),
        }
    for key, val in out["checkpoints"]["120"].items():
        if key != "static_cost_Nm2" and val != x[key]:
            raise ValueError(f"Different final score for {key}")
    return out


def run(task):
    i, t, solver, mode = task
    stock = mode == "stock"
    off = mode in ("fade", "sudden")
    c = Hardware(
        **asdict(t),
        thumb=0.5,
        springs=not stock,
        ratios=None if stock else weights(),
        buffer=not stock,
    )
    c = replace(
        c,
        system="stock" if stock else "spiral",
        solver=solver,
        mode="soft_cut" if off else "powered",
        control="capped",
        duration=120,
        fade_ms=520 if mode == "fade" else 0,
        close="guard",
        release="recover",
        damper=1.0,
        feedback_ms=230,
        blend_ms=150,
    )
    row = collect(
        c,
        "stock" if stock else "fitted",
        50 if stock else 0,
        clearance=None if off else True,
        diagnose=assess,
    )
    return f"{i:03}_{solver}_{mode}", row


def main(o):
    out = OUT / "buffer" / "duration"
    out.mkdir(parents=True, exist_ok=True)
    tasks = [
        (i, t, solver, mode)
        for i, t in block("cylinder", 16, 40978111)
        for solver in ("native", "tangent")
        for mode in ("stock", "powered", "fade", "sudden")
    ]
    trials = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for key, row in pool.imap_unordered(run, tasks):
            write_json(out / (key + ".json"), row)
            trials[key] = row
            print(
                len(trials),
                len(tasks),
                key,
                row["retained"],
                row["aligned"],
                *[
                    round(row[k], 4)
                    for k in (
                        "drift_mm",
                        "rotation_deg",
                        "travel_excess_deg",
                        "final_slope_mm_s",
                    )
                ],
                flush=True,
            )
    write_json(out / "metrics.json", dict(sorted(trials.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    main(parser.parse_args())
