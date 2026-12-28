"""Test both mounts on identical perturbed props with all optical checks enabled."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cup_trials
import nail_scan
import nail_trials
import numpy as np
import rim_trials
import wrist_validate
from elastic_card import Stock
from magic_cups_model import FAR, NEAR, UP
from magic_model import OUT
from magic_record import physical
from wrist_sensor import LOW, P, spec
from wrist_transfer import RUN, TASKS

FILE = OUT / "transfer_trials.json"
CODES = ("original", "low")


def cases():
    for i, (kind, mu, options) in enumerate(wrist_validate.cases()):
        yield "wristrise", kind + "_" + str(i), {"mu": mu, **options}
    for name, use, info in cup_trials.jobs():
        if use and name.startswith("shift_"):
            yield "cups", name, info
    for name, use, info in nail_scan.jobs():
        if use and name.startswith("raised_"):
            yield "scanpick", name, {"scan": True, **info}
    for name, use, info in nail_trials.jobs():
        if use and name.startswith("offset_"):
            yield "nailpick", name, info
    for name, key, info in rim_trials.jobs():
        if key == "firm" and name.startswith("offset_"):
            yield "edgepick", name, {"force": 0.94, **info}


def jobs():
    for task, tag, opts in cases():
        for mount in CODES:
            yield task, tag, opts, mount


def options(task, source):
    opts = source.copy()
    if task == "wristrise":
        opts.update(
            stock=Stock(
                **{k: opts.pop(k) for k in ("modulus_gpa", "thickness_mm") if k in opts}
            ),
            sparse=True,
        )
    if task == "cups":
        opts["near"], opts["far"] = [
            anchor + UP[:, :2] @ np.asarray(v) * 0.001
            for anchor, v in zip((NEAR, FAR), opts.pop("offset_mm"), strict=True)
        ]
    if task == "edgepick":
        opts["sparse"] = True
    return opts


def direct(task, params, mount):
    known = (
        "Unreliable",
        "Cannot establish",
        "Motion outside",
        "No fresh lift",
        "Coin missing",
        "Cannot confirm cup",
        "No reliable wrist",
        "Ball not confirmed",
        "Cannot verify the ball",
        "No reliable initial cup",
        "Two unobstructed",
    )
    try:
        m, r, info, _ = RUN[task](low=mount == "low", **options(task, params))
    except ValueError as err:
        if not str(err).startswith(known):
            raise
        return {"passed": False, "refused": True, "reason": str(err)}
    check = physical(m, r)
    assert spec(m)["optical_center_mm"] == (LOW if mount == "low" else P).tolist()
    fields = (
        "lift_mm",
        "placement_error_mm",
        "height_error_mm",
        "pair_lift_mm",
        "final_base_error_mm",
        "end_exposed_mm",
        "max_exposed_mm",
        "peak_digit_n",
        "peak_digit_load_n",
        "contacts",
        "decision",
        "rig_contact_steps",
        "unwanted_contact_steps",
        "thumb_slide_duty",
    )
    return {
        "passed": bool(info["passed"] and check["actuator_checks"]),
        "refused": False,
        "action_passed": bool(info["passed"]),
        "state_sha256": check["state_sha256"],
        "control_sha256": check["control_sha256"],
        "actuators": check["actuator_checks"],
        "max_overlap_mm": check["peak_overlap_mm"],
        "hand_abs_work_j": float(
            np.sum(abs(r["torque_nm"][:, 34:56] * r["qvel"][:, 34:56])) * m.opt.timestep
        ),
        **{k: info[k] for k in fields if k in info},
    }


def run(job):
    task, name, params, mount = job
    result = direct(task, params, mount)
    print(task, name, mount, result["passed"], result.get("reason", ""), flush=True)
    return {"task": task, "name": name, "options": params, "mount": mount, **result}


def summary(rows):
    assert [(r["task"], r["name"], r["options"], r["mount"]) for r in rows] == list(
        jobs()
    )
    data = {}
    for task in TASKS:
        subset = [r for r in rows if r["task"] == task]
        stats = {}
        for key in CODES:
            group = [v for v in subset if v["mount"] == key]
            complete = [v for v in group if not v["refused"]]
            for r in complete:
                assert r["passed"] == (r["action_passed"] and r["actuators"])
            stats[key] = {
                "n": len(group),
                "passed": sum(v["passed"] for v in group),
                "refused": sum(v["refused"] for v in group),
                "why": dict(Counter(r["reason"] for r in group if r["refused"])),
            }
        w = {"both": 0, "original_only": 0, "low_only": 0, "neither": 0}
        for a, b in zip(subset[::2], subset[1::2], strict=True):
            assert a["options"] == b["options"] and a["name"] == b["name"]
            w[
                ("neither", "original_only", "low_only", "both")[
                    int(a["passed"]) + 2 * int(b["passed"])
                ]
            ] += 1
        data[task] = {**stats, "paired": w}
    return data


def record(workers=4, check=False):
    if check:
        doc = json.loads(FILE.read_text())
        assert doc["origin"] == "simulation" and doc["summary"] == summary(
            doc["trials"]
        )
    else:
        temp = FILE.with_suffix(".part.jsonl")
        with temp.open("w") as log, ProcessPoolExecutor(workers) as pool:
            rows = []
            for row in pool.map(run, jobs(), buffersize=2 * workers):
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                rows.append(row)
        doc = {"origin": "simulation", "trials": rows, "summary": summary(rows)}
        FILE.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        temp.unlink()
    print(doc["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    record(**vars(p.parse_args()))
