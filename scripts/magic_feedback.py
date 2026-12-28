"""Paired RGB-guided versus fixed travel of a windowed card."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from magic_model import OUT
from magic_record import physical
from magic_rise import perform

MUS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)


def run(mu):
    m, d, r, _ = perform(adaptive=True, friction=mu)
    e = physical(m, d)
    y = r["rgb"]["return"]
    item = {
        "mu": mu,
        "visible_mm": y["visible_mm"],
        "strips": y["strips"],
        "correction_mm": y["correction_mm"],
        "end_exposed_mm": r["end_exposed_mm"],
        "max_exposed_mm": r["max_exposed_mm"],
        "packet_drift_mm": r["packet_drift_mm"],
        "passed": e["actuator_checks"] and r["passed"],
        "state_sha256": e["state_sha256"],
        "actuator_checks": e["actuator_checks"],
    }
    print("RGB", item, flush=True)
    return item


def check():
    fixed = json.loads((OUT / "rise_trials.json").read_text())["jobs"]
    fixed = {
        r["slide_mu"]: r
        for r in fixed
        if r["test"] == "nominal" or r["test"].startswith("mu_")
    }
    follow = json.loads((OUT / "rise_feedback.json").read_text())
    assert [k["mu"] for k in follow] == list(MUS)
    for k in follow:
        prev = fixed[k["mu"]]
        assert k["max_exposed_mm"] == prev["max_exposed_mm"]
        assert k["actuator_checks"]
        if not k["correction_mm"]:
            assert k["state_sha256"] == prev["state_sha256"]
        if k["mu"] == 0.4:
            assert not prev["passed"] and k["passed"]
            assert (
                k["state_sha256"]
                == json.loads((OUT / "guidedrise.json").read_text())["state_sha256"]
            )
    print(
        "Fixed",
        sum(fixed[x]["passed"] for x in MUS),
        "guided",
        sum(k["passed"] for k in follow),
        "out of",
        len(MUS),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not args.check:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run, MUS))
        (OUT / "rise_feedback.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )
    check()
