"""Follow each calibrated mixed hand from pickup to release with independent object draws."""

import argparse
from dataclasses import asdict, replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import readings
from glove_contact import REOPEN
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


def run(job):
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
        diagnose=observe,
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
    main(p.parse_args().jobs)
