"""Ablate return aiming with identical initial conditions and test dropouts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

import mujoco as mj
import numpy as np
from dual_pass import Deferred, aperture, aperture_ok
from dual_trial import NQ, SIDES, model, physical, simulate
from magic_model import OUT
from pass_trials import conditions
from roundtrip import EMPTY_RIGHT_MM, NAME, perform, plan

FILE = OUT / "roundtrip_trials.json"
SEED = 672105
ATTACKS = {
    1840: ("release_right", 1760),
    6160: ("center_right", 6080),
    6840: ("release_left", 6800),
}


def jobs():
    for k, dt in (("nominal", 0.000125), ("coarse", 0.00025), ("fine", 0.0000625)):
        yield "empty_" + k, {"dt": dt}, None
        yield k, {"dt": dt}, None
    yield "fixed", {"correction": False}, None
    for stamp in ATTACKS:
        for side in SIDES:
            for key in ("missing", "frozen"):
                yield key + "_" + side + "_" + str(stamp), {}, [side, key, stamp]
    for key, data in conditions(SEED):
        if key.startswith("mixed"):
            for use in (True, False):
                yield key, data | {"correction": use}, None


def empty(dt):
    m = model(dt=dt)
    d, p, u = plan(m)
    d.qpos[NQ : NQ + 3] = [1.4, 0.1, 1.2]
    mj.mj_forward(m, d)
    n = round(0.001 / dt)
    r = simulate(m, d, p[:, :6841], u[: 6840 * n])
    assert not r["loads"].any() and not r["other_contacts"]
    return [aperture(m, r["qpos"][t * n, :NQ], "right") for t in (6800, 6840)]


def run(job):
    name, settings, issue = job
    row = {"name": name, "settings": settings, "issue": issue}
    if name.startswith("empty"):
        return row | {"gap_mm": empty(**settings)}

    def override(side, t, frame):
        if issue and issue[2] == t and side == issue[0]:
            if issue[1] == "missing":
                return np.zeros_like(frame)
            return saved[side + "_rgb_" + str(ATTACKS[t][1])]
        return frame

    # Until an injected image fault the commands and inputs are nominal.
    # For all physical variants acquire fresh images from their own trajectories.
    with np.load(OUT / (NAME + ".npz")) if issue else nullcontext() as saved:
        try:
            m, r, o, _ = perform(
                inspect=False, saved=saved, override=override, **settings
            )
        except Deferred as e:
            row.update(stage=e.step, passed=False, last=e.trace[-2:])
        else:
            stats = physical(m, r)
            row.update(
                stage="end",
                passed=stats["actuator_checks"] and o["passed"],
                **{
                    k: stats[k]
                    for k in (
                        "actuator_checks",
                        "state_sha256",
                        "control_sha256",
                        "wrist_torque_nm",
                        "other_contacts",
                        "speed_fraction",
                        "peak_overlap_mm",
                    )
                },
                **{
                    k: o[k]
                    for k in (
                        "shared_ms",
                        "unsupported_steps",
                        "min_pair_and_max_opposite_n",
                        "peak_digit_n",
                        "outward_mm",
                        "return_error_mm",
                        "last_300ms_drift_in_hand_mm",
                        "stereo_error_mm",
                        "other_digits_or_palm_n",
                    )
                },
            )
            if settings.get("finish") == "optical":
                row["optical_finish_mm"] = next(
                    v["return_mm"] for v in o["observations"] if "return_mm" in v
                )
            row["optical_offset_mm"] = next(
                v["optical_offset_mm"] for v in o["observations"] if v["ms"] == 6160
            )
    print(
        name, settings.get("correction", True), row["stage"], row["passed"], flush=True
    )
    return row


def summary(rows):
    for r, (k, d, issue) in zip(rows, jobs(), strict=True):
        assert (r["name"], r["settings"], r["issue"]) == (k, d, issue)
        if k.startswith("empty"):
            assert (
                not aperture_ok(*r["gap_mm"], EMPTY_RIGHT_MM)
                and abs(r["gap_mm"][1] - EMPTY_RIGHT_MM) < 0.05
            )
            continue
        if issue:
            assert r["stage"] == ATTACKS[issue[2]][0] and not r["passed"]
        if r["passed"]:
            assert (
                r["stage"] == "end" and r["actuator_checks"] and not r["other_contacts"]
            )
            assert (
                r["unsupported_steps"] == 0
                and min(r["shared_ms"]) > 100.0
                and r["return_error_mm"] < 1.5
            )
        if k == "nominal":
            ref = json.loads((OUT / (NAME + ".json")).read_text())
            assert r["passed"] and all(
                r[key] == ref[key]
                for key in (
                    "state_sha256",
                    "control_sha256",
                    "shared_ms",
                    "return_error_mm",
                )
            )
    result = {}
    for name, use in (("aimed", True), ("fixed", False)):
        group = [
            r
            for r in rows
            if r["name"].startswith("mixed") and r["settings"]["correction"] == use
        ]
        successful = [r for r in group if r["passed"]]
        result[name] = {
            "n": len(group),
            "passed": len(successful),
            "stops": {
                k: sum(r["stage"] == k for r in group)
                for k in sorted({r["stage"] for r in group} - {"end"})
            },
            "failed_final_checks": sum(
                r["stage"] == "end" and not r["passed"] for r in group
            ),
            "worst_return_mm_passed": max(
                (r["return_error_mm"] for r in successful), default=None
            ),
            "median_return_mm_passed": float(
                np.median([r["return_error_mm"] for r in successful])
            )
            if successful
            else None,
            "max_load_n_passed": max(
                (r["peak_digit_n"] for r in successful), default=None
            ),
            "min_return_overlap_ms_passed": min(
                (r["shared_ms"][1] for r in successful), default=None
            ),
        }
    return result


def record(check=False, workers=4):
    if check:
        data = json.loads(FILE.read_text())
        assert data["summary"] == summary(data["trials"])
    else:
        part = FILE.with_suffix(".part.jsonl")
        rows = []
        with ProcessPoolExecutor(workers) as pool, part.open("w") as log:
            for row in pool.map(run, jobs(), buffersize=workers * 2):
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
        data = {
            "origin": "simulation",
            "seed": SEED,
            "summary": summary(rows),
            "trials": rows,
        }
        FILE.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        part.unlink()
    print(data["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    record(**vars(p.parse_args()))
