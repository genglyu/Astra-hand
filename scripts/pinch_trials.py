"""Sensitivity to sheet thickness, panel spacing, time step and contact coefficients."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from elastic_card import Stock
from magic_model import OUT
from magic_pinch import simulate
from pinch_model import DT, OFFSET

FILE = OUT / "pinch_trials.json"


def jobs():
    yield "reference", {}
    for n in (1, 5, 7, 11, 13, 15):
        yield f"panels_{n}", {"stock": Stock(panels=n)}
    yield "aligned", {"offset": np.zeros(3)}
    yield "cross_only", {"offset": np.array([OFFSET[0], 0.0, 0.0])}
    yield "half_step", {"dt": DT * 0.5}
    yield "coarse_step", {"dt": DT * 2}
    for x in (0.1, 0.16, 0.20, 0.25, 0.275, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7):
        yield f"pair_{x}", {"mu": x}
    for x in (0.15, 0.25, 0.45, 0.6, 0.8):
        yield f"pad_{x}", {"pad": x}
    for x in (0.45, 0.60, 0.90, 1.05):
        yield f"load_{x}", {"goal": x}


def run(row):
    label, options = row
    _, data, stats = simulate(**options)
    t = np.arange(len(data["normal_n"])) * data["dt"]
    x = data["relative_mm"][:-1, 1]
    x = x - x[0]
    n = data["normal_n"]
    f = data["shear_n"]
    on = (t > 0.48) & (t < 1.35) & (x < 0.2) & (n > 0.1)
    mid = (t > 1.5) & (t < 2.0) & (n > 0.1)
    result = {
        "test": label,
        **{
            k: stats[k]
            for k in (
                "passed",
                "slide_mu",
                "pad_mu",
                "control_sha256",
                "state_sha256",
                "worst_overlap_mm",
                "normal_rest_n",
                "max_tilt_deg",
                "sheet_slip_mm",
                "finger_patch_motion_mm",
                "contact_elsewhere_steps",
                "fingertip_load_fraction",
                "step_us",
                "peak_hinge_deg",
                "initial_offset_mm",
                "normal_goal_n",
            )
        },
    }
    result.update(
        panels=stats["stock"]["panels"],
        peak_ratio=float(np.max(f[on] / n[on])) if on.any() else None,
        moving_ratio=float(np.median(f[mid] / n[mid])) if mid.any() else None,
        travel_during_read_mm=float(np.ptp(x[mid])) if mid.any() else 0.0,
    )
    print(
        label,
        result["passed"],
        *(
            round(result[x], 4) if result[x] is not None else "-"
            for x in ("peak_ratio", "moving_ratio", "travel_during_read_mm")
        ),
        round(result["sheet_slip_mm"][1], 3),
        flush=True,
    )
    return result


def check():
    x = json.loads(FILE.read_text())
    assert [key for key, _ in jobs()] == [v["test"] for v in x]
    ref = json.loads((OUT / "pinch.json").read_text())
    assert x[0]["state_sha256"] == ref["state_sha256"]
    for k in x:
        if (
            k["step_us"] == ref["step_us"]
            and k["normal_goal_n"] == ref["normal_goal_n"]
        ):
            assert k["control_sha256"] == ref["control_sha256"]
    print("Verified", len(x), "matched conditions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if not args.check:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run, jobs()))
        FILE.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    check()
