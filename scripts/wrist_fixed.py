"""A lower-force fixed control for checking the cost of RGB-guided card return."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from elastic_card import Stock
from magic_model import OUT
from magic_record import physical
from wrist_rise import perform
from wrist_validate import cases

OUTFILE = OUT / "wrist_fixed.json"
FIXED = (3.6, 0.95)


def evaluate(task):
    group, mu, opt = task
    stock = Stock(
        **{k: v for k, v in opt.items() if k in ("modulus_gpa", "thickness_mm")}
    )
    m, r, info, _ = perform(
        mu,
        adaptive=False,
        sparse=True,
        stock=stock,
        pad_card=opt.get("pad_card"),
        case_slide=opt.get("case_slide"),
        fixed_change=FIXED,
    )
    limits = physical(m, r)
    result = {
        "group": group,
        "mu": mu,
        "options": opt,
        "policy": "medium",
        "passed": limits["actuator_checks"] and info["passed"],
        "state_sha256": limits["state_sha256"],
        "final_mm": info["end_exposed_mm"],
        "card_peak_mm": info["max_exposed_mm"],
        "hand_abs_work_j": float(
            np.abs(r["torque_nm"][:, 34:56] * r["qvel"][:, 34:56]).sum() * r["dt"]
        ),
        "thumb_n_s": float(r["normal_n"][:, 1, 1].sum() * r["dt"]),
    }
    print(mu, result["passed"], result["final_mm"], flush=True)
    return result


def summarize(rows):
    checks = json.loads((OUT / "wrist_validation.json").read_text())["rows"]
    outcome = {}
    for key in ("fixed", "medium", "strong", "adaptive"):
        group = [r for r in [*checks, *rows] if r["policy"] == key]
        for r, task in zip(group, cases(), strict=True):
            assert (r["group"], r["mu"], r["options"]) == task
        outcome[key] = {
            "passed": sum(r["passed"] for r in group),
            "work_j": float(np.mean([r["hand_abs_work_j"] for r in group])),
            "thumb_n_s": float(np.mean([r["thumb_n_s"] for r in group])),
        }
    return outcome


def check():
    data = json.loads(OUTFILE.read_text())
    assert data["summary"] == summarize(data["rows"])
    assert tuple(data["change_mm_n"]) == FIXED
    print(data["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        with ProcessPoolExecutor(args.workers) as pool:
            observations = list(pool.map(evaluate, cases()))
        data = {
            "change_mm_n": FIXED,
            "rows": observations,
            "summary": summarize(observations),
        }
        OUTFILE.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    check()
