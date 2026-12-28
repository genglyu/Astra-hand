"""Probe each direction at the edge of the local compression stop."""

import argparse
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import simulate
from glove_balance import absolute
from glove_hysteresis import Spiral, StopBuffer, plant, reference
from glove_isolation import BEFORE, OUT, measure_pair, pulse
from glove_model import write_json
from glove_precision import protocol
from glove_servo import CAPPED

J = StopBuffer.axis


def move(c, cfg, enabled, start, sign):
    path = pulse(J, sign)
    path[0][:, J] += np.deg2rad(start) - path[0][0, J]
    physical = plant(c, cfg, 1.0)
    if enabled:
        physical = StopBuffer(physical)
    return simulate(
        c,
        "drive",
        CAPPED,
        damper=1.0,
        trajectory=path,
        reference_law=reference(cfg, 1.0),
        test_spring=physical,
    )


def run(task):
    i, c, enabled, sign = task
    c = replace(c, estimate_ms=6)
    cfg = Spiral(ratios=absolute())
    start = 1 - 0.5 * sign
    name = f"{i:03}_{int(enabled)}_{'enter' if sign < 0 else 'leave'}"
    test, t = move(c, cfg, enabled, start, sign)
    base, b = move(c, cfg, enabled, start, 0.0)
    u = measure_pair(t, b, J, sign)
    q = np.rad2deg(t["q"][:, J])
    present = t["passive"][:, J]
    z = (1 - q[:-1]).clip(0, 1)
    np.testing.assert_allclose(
        present, int(enabled) * 0.05285 * z * z * (3 - 2 * z), rtol=0, atol=1e-12
    )
    fixed = np.arange(22) != J
    np.testing.assert_array_equal(t["command"][:, fixed], b["command"][:, fixed])
    offset = q[-600:] - start - sign
    u.update(
        buffer=enabled,
        case=i,
        seed=c.seed,
        start_deg=start,
        last_max_deg=float(np.max(abs(offset))),
        last_pp_deg=float(np.ptp(offset)),
        min_gap_deg=float(q.min()),
        end_deg=float(q[-250:].mean()),
        buffer_peak_Nm=float(present.max()),
        contact_ms=int(np.count_nonzero(present)),
        torque_ratio=test["max_effort_ratio"],
        depth_mm=max(test["depth_mm"], base["depth_mm"]),
        command_clips=int(np.count_nonzero(t["clips"])),
        motion_clips=int(np.count_nonzero(t["clips"][BEFORE - 8 :])),
        peak_seated_mNm=float(abs(t["torque"][-600:, J]).max() * 1000),
        minimum_during_motion_deg=float(q[BEFORE - 8 :].min()),
    )
    u["pass"] = bool(
        0.8 <= u["amplitude_deg"] <= 1.2
        and u["last_max_deg"] <= 0.25
        and u["last_pp_deg"] <= 0.2
    )
    return name, u


def main(args):
    tasks = [
        (i, c, enabled, sign)
        for i, (_, c, _, _) in enumerate(protocol(32, 29716532, "short"))
        for enabled in (False, True)
        for sign in (-1, 1)
    ]
    results = {}
    with get_context("spawn").Pool(args.jobs) as pool:
        for name, u in pool.imap_unordered(run, tasks):
            results[name] = u
            print(
                len(results),
                name,
                u["pass"],
                round(u["last_max_deg"], 5),
                round(u["last_pp_deg"], 5),
                round(u["min_gap_deg"], 5),
                round(u["adjacent_paired_deg"], 5),
                flush=True,
            )
    write_json(OUT / "buffer/margin/metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    main(p.parse_args())
