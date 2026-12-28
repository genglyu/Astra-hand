"""Paired left and right tests, with the same mixed perturbations as the original arm."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from catch_trials import new_cases
from dual_drop import Withheld, perform
from dual_trial import SIDES, physical
from magic_model import OUT

FILE = OUT / "dual_trials.json"


def cases():
    for side in SIDES:
        for tag, params in new_cases():
            yield side, tag, params
        for tag, opt in [
            ("nominal", {}),
            ("fine", {"dt": 0.0000625}),
            ("coarse", {"dt": 0.00025}),
            ("lost_primary", {}),
            ("lost_opposite", {}),
            ("lost_landing", {}),
            ("lost_final", {}),
            ("frozen_opposite", {}),
            ("frozen_primary", {}),
            ("frozen_final", {}),
        ]:
            yield side, tag, opt


def one(job):
    side, name, settings = job
    other = SIDES[1 - SIDES.index(side)]
    mask = {
        "lost_primary": (side, 1160),
        "lost_opposite": (other, 1020),
        "lost_landing": (side, 2940),
        "lost_final": (side, 3340),
    }
    frozen = {
        "frozen_primary": (side, 1020, 1160),
        "frozen_opposite": (other, 1020, 1160),
        "frozen_final": (side, 3280, 3340),
    }
    frames = {}

    def transform(which, t, im):
        frames[which, t] = im
        if name in frozen:
            s, a, b = frozen[name]
            if which == s and t == b:
                return frames[s, a]
        return im

    row = {"side": side, "name": name, "parameters": settings}
    try:
        m, r, obs, _ = perform(
            side,
            inspect=False,
            mask=[mask.get(name)],
            optical_override=transform,
            **settings,
        )
    except Withheld as exc:
        row.update(passed=False, released=False, opened=False, reason=str(exc))
    else:
        p = physical(m, r)
        row.update(
            passed=bool(p["actuator_checks"] and obs["passed"]),
            released=True,
            opened=obs["decision"]["open_ms"] is not None,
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
                    "decision",
                    "before",
                    "after",
                    "peak_palm_force_n",
                    "head_audit",
                    "observations",
                    "drop_mm",
                    "free_ms",
                    "ballistic_residual_um",
                    "opposite_hand_peak_n",
                    "pinch_share",
                    "final_tilt_deg",
                    "reason",
                )
                if k in obs
            }
        )
        if name in ("lost_final", "lost_landing", "frozen_final"):
            assert not row["opened"]
            block = slice(0, 22) if side == "right" else slice(22, 44)
            final = r["ctrl"][round(3.42 / m.opt.timestep) :, block]
            assert np.all(final == final[0])
            row["withheld_final_verified"] = True
    print(side, name, row["released"], row["opened"], row["passed"], flush=True)
    return row


def summary(rows):
    for r, (side, name, params) in zip(rows, cases(), strict=True):
        assert (r["side"], r["name"], r["parameters"]) == (side, name, params)
        if name in ("nominal", "coarse"):
            assert r["passed"]
        if name == "fine":
            # Both fine-step disks settle, but the last two silhouettes
            # fail the conservative edge test. Preserve the failed action.
            assert r["released"] and r["before"]["stable"]
            assert r["actuator_checks"] and not r["passed"] and not r["opened"]
            assert all(not im["accepted"] for im in r["observations"][-2:])
        if name == "nominal":
            report = json.loads((OUT / ("dual" + side + ".json")).read_text())
            assert all(
                r[k] == report[k]
                for k in ("state_sha256", "control_sha256", "observations")
            )
        if name.startswith(("lost", "frozen")):
            assert not r["opened"]
            assert r.get("withheld_final_verified", False) == r["released"]
            assert r["released"] == (
                name in ("lost_final", "lost_landing", "frozen_final")
            )
        if r["passed"]:
            assert (
                r["opened"]
                and r["released"]
                and r["actuator_checks"]
                and not r["other_contacts"]
            )
            assert (
                r["before"]["stable"]
                and r["after"]["stable"]
                and r["opposite_hand_peak_n"] == 0.0
            )
    byside = {}
    for key in SIDES:
        v = [r for r in rows if r["side"] == key and r["name"].startswith("new")]
        op = [r for r in v if r["opened"]]
        ok = [
            r
            for r in op
            if r.get("before", {}).get("stable") and r.get("after", {}).get("stable")
        ]
        byside[key] = {
            "n": len(v),
            "released": sum(r["released"] for r in v),
            "opened": len(op),
            "stable_open": len(ok),
            "passed": sum(r["passed"] for r in v),
            "withheld_after_release": sum(r["released"] and not r["opened"] for r in v),
            "over_85_mm": sum(r.get("drop_mm", 0.0) > 85.0 for r in ok),
            "failures": [r["name"] for r in v if not r["passed"]],
        }
    byside["different_pass_outcome"] = sorted(
        set(byside["left"]["failures"]) ^ set(byside["right"]["failures"])
    )
    return byside


def record(workers=5, check=False):
    if check:
        doc = json.loads(FILE.read_text())
        assert doc["summary"] == summary(doc["trials"])
    else:
        tmp = FILE.with_suffix(".part.jsonl")
        with ProcessPoolExecutor(workers) as pool, tmp.open("w") as stream:
            rows = []
            for row in pool.map(one, cases(), buffersize=workers * 2):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
        doc = {"origin": "simulation", "trials": rows, "summary": summary(rows)}
        FILE.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        tmp.unlink()
    print(doc["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    record(**vars(p.parse_args()))
