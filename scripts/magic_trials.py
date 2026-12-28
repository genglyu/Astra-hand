"""Sensitivity and convergence of the flexible card and the T800 thumb slide."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from elastic_card import COUNT, Stock, sag_test
from magic_model import OUT
from magic_record import physical
from magic_rise import DEFAULT, DT, LOAD, perform

THIN = 10.0 / COUNT


def variants():
    yield "nominal", DEFAULT, DT, LOAD, 0.2
    yield "10mm_deck", Stock(thickness_mm=THIN), DT, LOAD, 0.2
    yield "rigid", Stock(panels=1), DT, LOAD, 0.2
    for n in (5, 7, 13, 17):
        yield f"panels_{n}", Stock(panels=n), DT, LOAD, 0.2
    yield "half_dt", DEFAULT, DT / 2, LOAD, 0.2
    for E in (1.6, 2.3, 3.7, 4.5):
        yield f"E_{E}", Stock(modulus_gpa=E), DT, LOAD, 0.2
    for mu in (0.1, 0.15, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8):
        yield f"mu_{mu}", DEFAULT, DT, LOAD, mu
    for force in (1.0, 1.5, 2.0, 3.0, 3.5):
        yield f"load_{force}", DEFAULT, DT, force, 0.2


def evaluate(params):
    name, stock, dt, force, mu = params
    m, d, r, _ = perform(guard=False, stock=stock, force=force, friction=mu, dt=dt)
    e = physical(m, d)
    r.update(
        {
            k: e[k]
            for k in [
                "actuator_checks",
                "peak_overlap_mm",
                "speed_fraction",
                "step_us",
                "control_sha256",
                "state_sha256",
            ]
        }
    )
    r.update(test=name, goal_n=force, slide_mu=mu)
    r["passed"] &= r["actuator_checks"]
    print(
        name,
        r["passed"],
        *(
            f"{r[x]:.4f}"
            for x in (
                "max_exposed_mm",
                "peak_bow_mm",
                "end_exposed_mm",
                "packet_rotation_deg",
                "return_error_mm",
            )
        ),
        flush=True,
    )
    return r


def material():
    rows = [(replace(DEFAULT, panels=n), DT) for n in (5, 7, 9, 13, 17)]
    rows.extend([(DEFAULT, DT / 2), (Stock(thickness_mm=THIN), DT)])
    rows.extend((Stock(modulus_gpa=E), DT) for E in (1.6, 2.3, 3.7, 4.5))
    return [sag_test(stock, dt)[0] for stock, dt in rows]


def check(data=None):
    r = data if data is not None else json.loads((OUT / "rise_trials.json").read_text())
    cases = {k["test"]: k for k in r["jobs"]}
    assert list(cases) == [row[0] for row in variants()]
    assert r["sag"] == material()
    for x in r["sag"]:
        assert abs(x["measured_sag_mm"] / x["linear_sag_mm"] - 1) < 0.05
        assert abs(x["measured_frequency_hz"] / x["linear_frequency_hz"] - 1) < 0.025
        assert x["first_peak_mm"] > x["second_peak_mm"] > x["measured_sag_mm"] > 0.0
    assert cases["rigid"]["peak_bow_mm"] < 1e-8
    assert cases["nominal"]["peak_bow_mm"] > 0.01
    for k in ("nominal", "half_dt", "10mm_deck", "panels_13"):
        assert cases[k]["passed"], k
    saved = json.loads((OUT / "rise.json").read_text())
    assert cases["nominal"]["state_sha256"] == saved["state_sha256"]
    print("Card cases", sum(x["passed"] for x in cases.values()), "/", len(cases))


def run(workers=7):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = list(pool.map(evaluate, variants()))
    result = {"sag": material(), "jobs": jobs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rise_trials.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    check(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        run(args.workers)
