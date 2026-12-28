"""Explain the gap between recognizing a coin in the palm and completing the trick.

Replay every positive gate that did not pass all dynamical criteria using the
unaltered exposures and verify the full state hash before assigning reasons.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from magic_record import physical
from peek_trials import entry, settings
from wrist_peek import PHOTOS, perform


def reasons(d, stats):
    if "reason" in d:
        return [d["reason"]]
    peaks = stats["peak_overlap_mm"]
    x, y, z = d["final_center_palm_mm"]
    tests = {
        "actuator_limits": stats["actuator_checks"],
        "no_module_contacts": d["rig_contact_steps"] == 0,
        "settled_before_reveal": d["settled_at_check"],
        "thumb_index_only": d["pinch_share"] > 0.996
        and d["other_early_digit_or_palm_n"] < 0.001,
        "initial_slip": d["initial_drift_mm"] < 1.2,
        "flight_time": 70.0 < d["palm_contact_ms"] - d["last_contact_ms"] < 155.0,
        "fall_range": 45.0 < d["drop_mm"] < 85.0,
        "ballistic_residual": d["ballistic_residual_um"] < 0.1,
        "final_support": d["final_support_fraction"] > 0.9,
        "final_tilt": d["final_tilt_deg"] < 13.0,
        "final_drift": d["final_drift_mm"] < 0.2,
        "final_position": 17.0 < x < 26.0 and abs(y) < 21.0 and 44.0 < z < 91.0,
        "pad_overlap": peaks["hand_prop"] < 0.6,
        "other_overlap": max(peaks[k] for k in ("hand_hand", "prop_prop", "other"))
        < 1e-6,
    }
    return [k for k, v in tests.items() if not v]


def selected(source):
    rows = json.loads((OUT / (source + ".json")).read_text())["trials"]
    return [
        (source, row)
        for row in rows
        if row["status"] == "opened" and not row["success"]
    ]


def replay(args):
    source, row = args
    policy = row["policy"]
    active, level = settings(policy)
    with np.load(OUT / (source + ".npz")) as z:
        saved = {
            "wrist_" + str(t): im
            for t, im in zip(PHOTOS, z[entry(row["name"], policy)], strict=True)
        }
    m, r, d, _ = perform(
        saved=saved,
        active=active,
        level=level,
        follow=policy.startswith("advance"),
        low=policy.startswith("advance_low"),
        inspect=False,
        **row["options"],
    )
    stats = physical(m, r)
    assert d["decision"] == row["decision"] and d["settled_at_check"] == row["stable"]
    assert stats["state_sha256"] == row["state_sha256"]
    failures = reasons(d, stats)
    assert failures
    print(
        row["name"],
        policy,
        failures,
        d.get("drop_mm"),
        d.get("initial_drift_mm"),
        flush=True,
    )
    return {
        "name": row["name"],
        "policy": policy,
        "source": source,
        "state_sha256": row["state_sha256"],
        "violations": failures,
        "statistics": {k: v for k, v in d.items() if k not in ("wrist", "decision")},
        "physics": {k: v for k, v in stats.items() if k not in ("peak_torque_nm",)},
    }


def audit(low=False, check=False, workers=2):
    source = "low_trials" if low else "catch_trials"
    dest = OUT / ("low_misses.json" if low else "catch_misses.json")
    tasks = selected(source)
    if check:
        items = json.loads(dest.read_text())["cases"]
        for (_, r), item in zip(tasks, items, strict=True):
            assert (
                item["name"] == r["name"]
                and item["policy"] == r["policy"]
                and item["source"] == source
            )
            assert (
                r["state_sha256"]
                == item["physics"]["state_sha256"]
                == item["state_sha256"]
            )
            assert item["violations"] == reasons(item["statistics"], item["physics"])
    else:
        with ProcessPoolExecutor(workers) as pool:
            items = list(pool.map(replay, tasks))
    reasons_by_policy = {}
    for k in sorted({t["policy"] for t in items}):
        for mixed in (False, True):
            key = k + ("_mixed" if mixed else "_single")
            reasons_by_policy[key] = dict(
                Counter(
                    v
                    for t in items
                    if t["policy"] == k and t["name"].startswith("new") == mixed
                    for v in t["violations"]
                )
            )
    result = {"origin": "simulation", "causes": reasons_by_policy, "cases": items}
    print(reasons_by_policy)
    if check:
        assert result == json.loads(dest.read_text())
    else:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    p.add_argument("--low", action="store_true")
    audit(**vars(p.parse_args()))
