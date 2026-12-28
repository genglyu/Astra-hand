"""Matched controls on a rigid table and a locally compressible runner."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from chop_mat import measure
from chop_mat_model import PaddedBench, pinch, surface
from chop_model import OUT
from chop_pickup import phase
from chop_trial import advance
from t800_record import prove

REPORT = OUT / "foundation.json"
RIGID = OUT / "hard.npz"


@lru_cache
def reference():
    b = PaddedBench()
    return b, pinch(b)


def run(job, save=False, check=False):
    k, mu = job
    b, (plan, cmd, q) = reference()
    b.m = surface(b, layer=k > 0, k=k or 28.0, mu=mu)
    st = b.initial(plan, q)
    d = advance(b.m, plan, cmd, state=st, indent=True)
    event = measure(b, d)
    p = phase(b.m, d)
    # The hard-surface negative control attempts the exact same indentation.
    # Contacts with the bare table count as unexpected in the normal task.
    event.update(
        stiffness_n_m=k,
        friction=mu,
        hard=k == 0.0,
        peak_speed_fraction=p["peak_speed_fraction"],
        limits=p["limit_errors"],
        unexpected=p["unexpected_contacts"],
        peak_on_stick_n=d["normal_n"][:, :2].sum(2).max(0).tolist(),
        target_sha256=hashlib.sha256(plan.tobytes() + cmd.tobytes()).hexdigest(),
        phase_ok=p["physical_limits_ok"],
        passed=bool(
            event["first_grasp_ok"]
            and p["physical_limits_ok"]
            and event["both_supported_before_release"]
        ),
    )
    if save or check:
        assert k == 0.0 and mu == 0.45
        data = {
            "qpos": d["qpos"],
            "ctrl": d["ctrl"],
            "dt": d["dt"],
            "table": b.edge,
            "B": b.B,
            "Z": b.Z,
            "goal": b.goal,
            "center": b.food,
            "contact_force": d["contact_force"],
            "finger_force": d["normal_n"],
        }
        prove(surface(b, visual=True, layer=False, mu=mu), data["qpos"], data["ctrl"])
        if save:
            np.savez_compressed(RIGID, **data)
        if check:
            with np.load(RIGID) as z:
                for key, v in data.items():
                    np.testing.assert_array_equal(v, z[key])
    return event


def jobs():
    return [
        (k, mu)
        for mu in (0.35, 0.45, 0.55)
        for k in (0.0, 14.0, 21.0, 25.0, 28.0, 31.0, 35.0, 42.0, 56.0, 84.0, 112.0)
    ]


def check():
    rows = json.loads(REPORT.read_text())
    assert len({row["target_sha256"] for row in rows}) == 1
    assert [(r["stiffness_n_m"], r["friction"]) for r in rows] == jobs()
    assert run((0.0, 0.45), check=True) == rows[jobs().index((0.0, 0.45))]
    pad = rows[jobs().index((28.0, 0.45))]
    assert pad["passed"] and pad["both_held_while_clear"]
    report = json.loads((OUT / "runner.json").read_text())
    assert all(pad[k] == v for k, v in report["temporary_grip"].items())
    print(
        "Matched pinch trials",
        len(rows),
        "identical hand commands and arm targets",
        flush=True,
    )


def test(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(run, jobs()))
    pair = (0.0, 0.45)
    assert run(pair, save=True) == rows[jobs().index(pair)]
    REPORT.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    if args.check:
        check()
    else:
        test(args.jobs)
