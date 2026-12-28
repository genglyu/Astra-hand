"""Counterfactual empty closure, adverse RGB inputs and paired physical handoffs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
from dual_pass import (
    BALANCED_EMPTY_MM,
    EMPTY_MM,
    NAMES,
    Deferred,
    aperture,
    aperture_ok,
    perform,
    plan,
)
from dual_trial import NQ, SIDES, model, physical, simulate
from magic_model import OUT

FILE = OUT / "pass_trials.json"
SEED = 754277


def conditions(seed=SEED):
    yield "nominal", {}
    yield "fine", {"dt": 0.0000625}
    yield "coarse", {"dt": 0.00025}
    yield "empty", {}
    yield "no_compensation", {"compensation": 0.0}
    for name in [
        "missing_giver",
        "missing_receiver",
        "frozen_giver",
        "frozen_receiver",
        "cut_receiver",
        "shift_receiver",
    ]:
        yield name, {}
    rng = np.random.default_rng(seed)
    for i in range(24):
        yield (
            f"mixed{i:02d}",
            {
                "mu": float(rng.uniform(0.45, 0.85)),
                "mass": float(rng.uniform(0.006, 0.009)),
                "bevel": float(rng.uniform(0.4, 0.56)),
                "angle": float(rng.uniform(6.0, 12.0)),
                "preload": float(rng.uniform(0.31, 0.45)),
            },
        )
    for i in range(12):
        bias = rng.normal(0.0, 1.0, 7)
        bias = bias / np.linalg.norm(bias) * (0.00035, 0.0007, 0.0014)[i // 4]
        yield f"offset{i:02d}", {"arm_bias": bias.tolist()}


def jobs():
    for name, opt in conditions():
        for s in SIDES:
            yield name, opt, s


def empty(side, *, balanced=False, dt=0.000125):
    m = model(dt=dt)
    d, p, u = plan(m, side, balanced=balanced)
    # An independent negative control, with the coin initialized far away
    # and falling freely. The robot executes only the pre-release segment.
    d.qpos[NQ : NQ + 3] = [1.4, 0.1, 1.2]
    mj.mj_forward(m, d)
    n = round(0.001 / m.opt.timestep)
    r = simulate(m, d, p[:, :1841], u[: 1840 * n])
    assert not r["loads"].any() and not r["other_contacts"]
    a, b = [aperture(m, r["qpos"][t * n, :NQ], side) for t in (1760, 1840)]
    reference = BALANCED_EMPTY_MM if balanced else EMPTY_MM
    assert not aperture_ok(a, b, reference) and abs(b - reference) < 0.05
    return {
        "empty_gap_mm": [a, b],
        "released": False,
        "passed": False,
        "stage": "calibration",
    }


def one(job):
    name, opt, side = job
    other = SIDES[1 - SIDES.index(side)]
    row = {"name": name, "receiver": side, "settings": opt}
    if name.startswith("empty"):
        return {**row, **empty(side, **opt)}
    cache = {}

    def override(cam, t, im):
        cache[cam, t] = im
        if t != 1840:
            return im
        if (
            name == "missing_giver"
            and cam == other
            or name == "missing_receiver"
            and cam == side
        ):
            return np.zeros_like(im)
        if (
            name == "frozen_receiver"
            and cam == side
            or name == "frozen_giver"
            and cam == other
        ):
            return cache[cam, 1760]
        if cam == side and name == "cut_receiver":
            from wrist_coin import brass

            _v, u = np.nonzero(brass(im))
            bad = im.copy()
            bad[:, : int(u.min() + 0.25 * np.ptp(u))] = 0
            return bad
        if cam == side and name == "shift_receiver":
            return np.roll(im, 11, axis=1)
        return im

    try:
        m, r, obs, _ = perform(side, inspect=False, override=override, **opt)
    except Deferred as exc:
        row.update(
            passed=False,
            released=exc.step in ("separate", "hold"),
            stage=exc.step,
            final_observations=exc.trace[-2:],
        )
    else:
        p = physical(m, r)
        row.update(
            stage="end",
            released=True,
            passed=bool(p["actuator_checks"] and obs["passed"]),
            completed=obs["passed"],
            **{
                k: p[k]
                for k in (
                    "actuator_checks",
                    "speed_fraction",
                    "other_contacts",
                    "control_sha256",
                    "state_sha256",
                    "peak_overlap_mm",
                    "wrist_torque_nm",
                    "hand_work_j",
                    "arm_work_j",
                )
            },
        )
        row.update(
            {
                k: obs[k]
                for k in (
                    "shared_load_ms",
                    "receiver",
                    "peak_digit_n",
                    "other_digits_or_palm_n",
                    "unsupported_steps",
                    "receiving_pair_min_n",
                    "translation_mm",
                    "max_center_error_after_transfer_mm",
                    "donor_clear",
                    "last_300ms_drift_mm",
                )
            }
        )
        row["final_observations"] = obs["observations"][4:6]
        if opt.get("refine"):
            row["restarts"] = sum(
                v.get(k, {}).get("restart", False)
                for v in obs["observations"]
                for k in SIDES
            )
            n = round(0.001 / m.opt.timestep)
            w = r["loads"][:, SIDES.index(side), 1:3]
            row["contact_starts_ms"] = (np.argmax(w > 0.03, axis=0) / n).tolist()
    print(name, side, row["stage"], row["passed"], flush=True)
    return row


def summary(rows):
    for row, (tag, opts, side) in zip(rows, jobs(), strict=True):
        assert (tag, opts, side) == (row["name"], row["settings"], row["receiver"])
        if row["stage"] == "end":
            assert row["passed"] == (row["completed"] and row["actuator_checks"])
        if row["passed"]:
            assert (
                row["unsupported_steps"] == 0
                and row["donor_clear"]
                and row["shared_load_ms"] > 100.0
            )
            assert not row["other_contacts"] and row["peak_digit_n"] < 3.0
        if tag == "nominal":
            ref = json.loads((OUT / (NAMES[side] + ".json")).read_text())
            assert all(
                row[k] == ref[k]
                for k in ("control_sha256", "state_sha256", "shared_load_ms")
            )
            assert row["passed"]
        if tag.startswith(("missing", "cut", "shift", "frozen")):
            assert row["stage"] == "release" and not row["released"]
        if tag == "empty":
            assert not aperture_ok(*row["empty_gap_mm"])
    result = {}
    for group in ("mixed", "offset"):
        result[group] = {}
        for side in SIDES:
            sub = [
                r for r in rows if r["name"].startswith(group) and r["receiver"] == side
            ]
            ok = [r for r in sub if r["passed"]]
            result[group][side] = {
                "n": len(sub),
                "passed": len(ok),
                "withheld": sum(not x["released"] for x in sub),
                "failed_after_release": sum(
                    x["released"] and not x["passed"] for x in sub
                ),
                "successes_peak_n": max((x["peak_digit_n"] for x in ok), default=None),
                "successes_min_shared_ms": min(
                    (x["shared_load_ms"] for x in ok), default=None
                ),
            }
    return result


def record(check=False, workers=5):
    if check:
        doc = json.loads(FILE.read_text())
        assert doc["summary"] == summary(doc["trials"])
    else:
        tmp = FILE.with_suffix(".part.jsonl")
        with ProcessPoolExecutor(workers) as pool, tmp.open("w") as log:
            rows = []
            for r in pool.map(one, jobs(), buffersize=workers * 2):
                rows.append(r)
                log.write(json.dumps(r, allow_nan=False) + "\n")
                log.flush()
        doc = {"origin": "simulation", "trials": rows, "summary": summary(rows)}
        FILE.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        tmp.unlink()
    print(doc["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    record(**vars(p.parse_args()))
