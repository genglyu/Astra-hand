"""Test active looking and compare two end effectors on the same edge setup."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from magic_record import physical
from magic_vision import palm_pose
from nail_coin import analyze
from nail_coin_model import TIPS, motion
from rim_coin import NAME, estimate, perform, pose
from rim_coin_model import BEGIN, EDGE, LAND, SIDE, W, initial, model
from t800_trial import simulate
from wrist_sensor import RIG


def matched(nail):
    """Same table, initial token, gravity, edge coordinates and landing target.

    The direct pinch uses the nominal starting coordinates in both controls.
    The archived edge trial uses the same token reset plus an RGB regrasp.
    """
    m = model(nail=nail)
    begin = EDGE + W[:, 0] * (BEGIN * 0.001)
    target = EDGE + W @ np.r_[LAND, SIDE, 0.0] * 0.001
    p, u, h = motion(m, begin, start=begin, target=target)
    d = initial(m, p, h)
    table = m.geom("surface").id
    token = m.geom("token").id
    tips = {m.geom(k).id for k in TIPS} if nail else set()
    rig = m.body(RIG).id
    hits = {"table_hand_steps": 0, "camera_steps": 0, "other_coin_steps": 0}

    def monitor(i, d):
        for pair in d.contact.geom:
            a, b = pair
            if token in (a, b):
                if (a if b == token else b) not in tips | {table}:
                    hits["other_coin_steps"] += 1
            elif table in (a, b):
                hits["table_hand_steps"] += 1
            if rig in (m.geom_bodyid[a], m.geom_bodyid[b]):
                hits["camera_steps"] += 1

    r = simulate(m, ("token",), None, u, p, state=d, monitor=monitor)
    info, _ = analyze(m, r, hits, target, begin)
    test = physical(m, r)
    return {
        "nail": nail,
        "initial": r["qpos"][0, 58:].tolist(),
        "target": target.tolist(),
        "actuator_checks": test["actuator_checks"],
        "peak_overlap_mm": test["peak_overlap_mm"],
        "state_sha256": test["state_sha256"],
        **info,
    }


def jobs():
    yield "nominal", "peek", {}
    yield "step", "peek", {"dt": 0.000125}
    for i, xy in enumerate(
        [
            (0.0, 0.0),
            (0.0, 2.0),
            (0.0, -2.0),
            (0.9, 0.0),
            (-0.9, 0.0),
            (0.6, 2.5),
            (-0.6, -2.5),
            (-0.6, 2.5),
            (0.6, -2.5),
            (1.6, 0.0),
            (-1.6, 0.0),
            (0.0, 3.6),
        ]
    ):
        for policy in ("preset", "low", "peek", "firm"):
            yield f"offset_{i}", policy, {"offset": list(xy), "spin": (i * 2.1) % 7.5}
    for tag, params in (
        ("wood1", {"table": 0.21}),
        ("wood2", {"table": 0.405}),
        ("wood3", {"table": 0.52}),
        ("pad1", {"friction": 0.50}),
        ("pad2", {"friction": 0.85}),
        ("mass", {"mass": 0.009}),
        ("stiff", {"compliance": 0.8}),
        ("damping", {"time_constant": 0.00145}),
        ("nearer", {"offset": [-4.0, 0.0]}),
        ("farther", {"offset": [4.0, 0.0]}),
    ):
        yield tag, "peek", params


def evaluate(job):
    tag, policy, cfg = job
    row = {"name": tag, "policy": policy, "cfg": cfg}
    try:
        m, r, info, _ = perform(
            look=policy != "preset",
            peek=2.6 if policy == "low" else 6.0,
            force=0.94 if policy == "firm" else 0.81,
            sparse=True,
            **cfg,
        )
    except ValueError as ex:
        if "Unreliable" not in str(ex):
            raise
        row.update(passed=False, delivered=False, refused=True, reason=str(ex))
    else:
        physics = physical(m, r)
        row.update(
            {
                k: info[k]
                for k in (
                    "lift_mm",
                    "slide_mm",
                    "after_slide_mm",
                    "decision",
                    "placement_error_mm",
                    "peak_digit_n",
                    "regrasp_duty",
                    "thumb_slide_duty",
                    "peak_tilt_deg",
                    "contacts",
                )
            }
        )
        row.update(
            passed=physics["actuator_checks"] and info["passed"],
            refused=False,
            thumb_drag_impulse_ns=float(
                r["normal_n"][: round(1.51 * r["dt"] ** -1), 0, 1].sum() * r["dt"]
            ),
            delivered=bool(
                physics["actuator_checks"]
                and info["lift_mm"] > 51.0
                and info["placement_error_mm"] < 1.5
                and info["settling_mm"] < 0.14
            ),
            state_sha256=physics["state_sha256"],
            peak_overlap_mm=physics["peak_overlap_mm"],
        )
    print(tag, policy, row["passed"], row["refused"], flush=True)
    return row


def stats(rows):
    results = {}
    for k in ("preset", "low", "peek", "firm"):
        group = [x for x in rows if x["name"].startswith("offset") and x["policy"] == k]
        results[k] = {
            "n": len(group),
            "success": sum(x["passed"] for x in group),
            "refused": sum(x["refused"] for x in group),
            "delivered": sum(x["delivered"] for x in group),
        }
    return results


def check():
    d = json.loads((OUT / "rim_trials.json").read_text())
    rows = d["trials"]
    for spec, entry in zip(jobs(), rows, strict=True):
        assert (entry["name"], entry["policy"], entry["cfg"]) == spec
    assert (
        rows[0]["state_sha256"]
        == json.loads((OUT / (NAME + ".json")).read_text())["state_sha256"]
    )
    assert rows[0]["passed"]
    with np.load(OUT / (NAME + ".npz")) as source:
        m = model()

        def measure(t):
            return pose(source[f"wrist_{t}"], palm_pose(m, source["qpos"][4 * t]))

        first, last = measure(1510), measure(1550)
        assert estimate([first, last]) is not None
        assert estimate([first, measure(910)]) is None
        assert estimate([first, dict(last, edge_xy_mm=[3.0, 2.5])]) is None
        assert (
            estimate(
                [dict(first, edge_xy_mm=[6.0, 0.0]), dict(last, edge_xy_mm=[6.0, 0.0])]
            )
            is None
        )
        for case in d["matched"]:
            assert case["initial"] == source["qpos"][0, 58:].tolist()
            assert case["passed"] == case["nail"] and case["actuator_checks"]
    assert d["offsets"] == stats(rows)
    print(d["offsets"])


def record(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(evaluate, jobs()))
        controls = list(pool.map(matched, [False, True]))
    data = {"trials": rows, "matched": controls, "offsets": stats(rows)}
    (OUT / "rim_trials.json").write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n"
    )
    check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        record(args.workers)
