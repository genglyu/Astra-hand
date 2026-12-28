"""Frozen return policy, tested on new settings and against two fixed actions."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from elastic_card import COUNT, Stock
from magic_model import OUT
from magic_record import physical
from wrist_rise import perform

NAME = "wrist_validation"
POLICIES = ("fixed", "strong", "adaptive")


def cases():
    for i in range(8):
        yield "between", 0.125 + i * 0.05, {}
    for mu in (0.075, 0.535):
        yield "outside", mu, {}
    for mu in (0.225, 0.425):
        for key, options in (
            ("thin_deck", {"thickness_mm": 10.0 / COUNT}),
            ("softer", {"modulus_gpa": 1.75}),
            ("stiffer", {"modulus_gpa": 4.3}),
            ("pad", {"pad_card": 0.69}),
            ("case", {"case_slide": 0.32}),
        ):
            yield key, mu, options


def test(job):
    case, policy = job
    group, mu, params = case
    row = {"group": group, "mu": mu, "options": params, "policy": policy}
    stock = Stock(
        **{k: v for k, v in params.items() if k in ("modulus_gpa", "thickness_mm")}
    )
    try:
        m, tr, r, _ = perform(
            mu,
            stock=stock,
            pad_card=params.get("pad_card"),
            case_slide=params.get("case_slide"),
            sparse=True,
            adaptive=policy == "adaptive",
            strong=policy == "strong",
        )
    except ValueError as e:
        if not any(s in str(e) for s in ("lower paper edge", "calibrated plateau")):
            raise
        row.update(passed=False, refused=True, reason=str(e))
    else:
        script = physical(m, tr)
        work = np.abs(tr["torque_nm"][:, 34:56] * tr["qvel"][:, 34:56])
        row.update(
            passed=r["passed"] and script["actuator_checks"],
            refused=False,
            decision=r["decision"],
            card_peak_mm=r["max_exposed_mm"],
            final_mm=r["end_exposed_mm"],
            box_drift_mm=r["packet_drift_mm"],
            actuators_ok=script["actuator_checks"],
            hand_abs_work_j=float(work.sum() * tr["dt"]),
            thumb_n_s=float(tr["normal_n"][:, 1, 1].sum() * tr["dt"]),
            state_sha256=script["state_sha256"],
        )
    print(
        group,
        round(mu, 3),
        policy,
        row["passed"],
        round(row.get("final_mm", -100.0), 3),
        flush=True,
    )
    return row


def summarize(rows):
    data = defaultdict(dict)
    jobs = [(x, y) for x in cases() for y in POLICIES]
    assert len(jobs) == len(rows)
    for row, ((group, mu, params), policy) in zip(rows, jobs, strict=True):
        assert (group, mu, params, policy) == (
            row["group"],
            row["mu"],
            row["options"],
            row["policy"],
        )
        if row["refused"]:
            assert not row["passed"] and policy == "adaptive"
        if row["passed"]:
            assert (
                row["actuators_ok"]
                and row["final_mm"] < 0.0
                and row["box_drift_mm"] < 7.0
            )
        for key in (group, "all"):
            r = data[key].setdefault(policy, {"trials": 0, "passed": 0, "refused": 0})
            r["trials"] += 1
            r["passed"] += int(row["passed"])
            r["refused"] += int(row["refused"])
    return dict(data)


def check():
    record = json.loads((OUT / (NAME + ".json")).read_text())
    assert record["groups"] == summarize(record["rows"])
    print(record["groups"]["all"])


def run(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(test, [(x, y) for x in cases() for y in POLICIES]))
    result = {"groups": summarize(rows), "rows": rows}
    (OUT / (NAME + ".json")).write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.check:
        check()
    else:
        run(args.workers)
