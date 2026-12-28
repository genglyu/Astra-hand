"""Offset sensitivity, guard failures, and the no-nail control on the exact trajectory."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from magic_record import physical
from magic_vision import palm_pose
from nail_coin import NAME, confirmation, perform
from nail_coin_model import POS, ROT, O, model
from nail_vision import carry, locate
from wrist_coin import brass


def jobs():
    yield "nominal", True, {}
    yield "no_nails", True, {"nail": False}
    for key, variation in [
        ("step", {"dt": 0.000125}),
        ("smaller_bevel", {"bevel": 0.22}),
        ("larger_bevel", {"bevel": 0.68}),
        ("low_friction", {"mu": 0.16}),
        ("middle_friction", {"mu": 0.26}),
        ("higher_friction", {"mu": 0.56}),
        ("short", {"ext": 1.25}),
        ("long", {"ext": 1.95}),
        ("heavier", {"mass": 0.01}),
        ("high", {"approach": 0.18}),
        ("low", {"approach": -0.56}),
        ("wide", {"grip": 2.5}),
        ("side1", {"spin": 1.875}),
        ("side2", {"spin": 3.75}),
        ("side3", {"spin": 5.625}),
    ]:
        yield key, True, variation
    rng = np.random.default_rng(3108)
    for i in range(16):
        angle = rng.uniform(-np.pi, np.pi)
        shift = (
            np.r_[np.cos(angle), np.sin(angle)] * (1.0, 2.5, 4.0, 6.0)[i // 4]
        ).tolist()
        spin = float(rng.uniform(0.0, 7.5))
        for use in (False, True):
            yield f"offset_{i}", use, {"shift": shift, "spin": spin}


def evaluate(job):
    tag, enabled, config = job
    row = {"case": tag, "wrist": enabled, "config": config}
    try:
        m, r, a, _ = perform(watch=False, register=enabled, **config)
    except ValueError as exc:
        if "Unreliable table registration" not in str(exc):
            raise
        row.update(passed=False, reason=str(exc))
    else:
        checks = physical(m, r)
        row.update(
            {
                k: a[k]
                for k in (
                    "lift_mm",
                    "placement_error_mm",
                    "peak_digit_n",
                    "peak_tilt_deg",
                    "grip_drift_mm",
                    "simultaneous_fraction",
                    "registration_mm",
                    "contacts",
                )
            }
        )
        row.update(
            passed=checks["actuator_checks"] and a["passed"],
            actuator_checks=checks["actuator_checks"],
            peak_overlap_mm=checks["peak_overlap_mm"],
            state_sha256=checks["state_sha256"],
        )
    print(tag, enabled, row["passed"], round(row.get("lift_mm", 0.0), 2), flush=True)
    return row


def dropout():
    m = model()
    failures = {}
    with np.load(OUT / (NAME + ".npz")) as src:
        rgb = src["wrist_0"]
        p = palm_pose(m, src["qpos"][0])
        v, u = np.nonzero(brass(rgb))
        for axis, ab in enumerate([u, v]):
            for side, k in [("low", 1.0), ("high", -1.0)]:
                for cut in (10, 25, 50, 100):
                    x = ab * k
                    im = rgb.copy()
                    keep = x < x.min() + cut * 0.01 * np.ptp(x) + 0.1
                    im[v[keep], u[keep]] = 0
                    failures[f"{axis}_{side}_{cut}"] = not locate(im, p, O)["accepted"]
        origin = np.array(locate(rgb, p, O)["surface_m"]) + [0.0, 0.0, 0.00105]
        stamp = 1250
        high = palm_pose(m, src["qpos"][stamp * 4])
        tip = high[0] + high[1] @ ROT.T @ ([0.0, 0.0, 1.05] - POS) * 0.001
        # At the high pose a coin on the table still looks like a disk.
        # A different view alone must not count as a successful lift.
        for key, photo in (("blank", np.zeros_like(rgb)), ("table", rgb)):
            failures[key] = not carry(photo, high, origin, tip)["accepted"]
        data = {k: src[k] for k in ("wrist_720", "wrist_1180", "wrist_1250")}
        data["wrist_1250"] = data["wrist_1180"]
        readings = json.loads((OUT / (NAME + ".json")).read_text())["observations"]
        failures["frozen"] = not confirmation(data, readings)
    return failures


def stats(rows):
    return {
        key: sum(
            t["passed"]
            for t in rows
            if t["wrist"] == u and t["case"].startswith("offset_")
        )
        for key, u in (("fixed", False), ("rgb", True))
    }


def check():
    d = json.loads((OUT / "nail_trials.json").read_text())
    rows = d["trials"]
    assert (
        rows[0]["state_sha256"]
        == json.loads((OUT / (NAME + ".json")).read_text())["state_sha256"]
    )
    assert (
        rows[0]["passed"]
        and rows[2]["passed"]
        and not rows[1]["passed"]
        and rows[1]["lift_mm"] < 0.1
    )
    for record, (tag, enabled, cfg) in zip(rows, jobs(), strict=True):
        assert (record["case"], record["wrist"], record["config"]) == (
            tag,
            enabled,
            cfg,
        )
    assert d["dropout"] == dropout() and all(d["dropout"].values())
    assert d["offsets"] == stats(rows)
    print(d["offsets"])


def record(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, jobs()))
    report = {"trials": rows, "dropout": dropout(), "offsets": stats(rows)}
    (OUT / "nail_trials.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    if opts.check:
        check()
    else:
        record(opts.workers)
