"""Measure time- and space-discretization sensitivity without rescoring the main test."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from skill_drive import Eyes
from skill_entry import run, save
from skill_world import OUT, Sample


def hold(report, force):
    score = report["score"]
    sample = report["sample"]
    step_us = sample["step_us"]
    result = {
        "step_us": step_us,
        "panels": sample["panels"],
        "passed": score["passed"],
        "failures": score["failures"],
        "lift_mm": score["final_lift_mm"],
        "tilt_deg": score["tilt_final_deg"],
        "state_sha256": score["state_sha256"],
    }
    if "both_duty" in score:
        n = round(1000 / step_us)
        f = force[n * report["times_ms"]["proof"] :, 1:3]
        low = f.min(1) <= 0.02
        assert score["both_duty"] == np.mean(~low)
        starts = np.flatnonzero(np.diff(np.r_[False, low, False].astype(int)) == 1)
        ends = np.flatnonzero(np.diff(np.r_[False, low, False].astype(int)) == -1)
        result.update(
            duty=score["both_duty"],
            duty_1ms=float(np.mean(f.reshape(-1, n, 2).mean(1).min(1) > 0.02)),
            low_intervals=len(starts),
            longest_us=float((ends - starts).max(initial=0) * step_us),
            finger_low_steps=(f <= 0.02).sum(0).tolist(),
            mean_force_n=f.mean(0).tolist(),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=OUT / "validation")
    p.add_argument("--out", type=Path, default=OUT / "resolution")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    reports = sorted(args.source.glob("random_card_*_predict.json"))
    if not reports:
        p.error("Missing primary trials")
    eyes = Eyes()
    summary = {}
    try:
        for idx, path in enumerate(reports):
            report = json.loads(path.read_text())
            if idx and "not_held" not in report["score"]["failures"]:
                continue
            sample = Sample(**report["sample"])
            with np.load(path.with_suffix(".npz")) as src:
                measures = [hold(report, src["force"])]
            for dt, panels in [(125.0, 9), (31.25, 9), (31.25, 13)]:
                varied = replace(sample, step_us=dt, panels=panels)
                fresh, tape = run(varied, eyes)
                save(
                    args.out
                    / f"{path.stem}_n{panels}_dt{dt:g}us_trial".replace(".", "p"),
                    fresh,
                    tape if not fresh["score"]["passed"] else None,
                )
                measures.append(hold(fresh, tape["force"]))
                del tape
                print(
                    path.stem,
                    dt,
                    panels,
                    measures[-1].get("duty"),
                    measures[-1]["failures"],
                    flush=True,
                )
            summary[path.stem] = sorted(
                measures, key=lambda v: (v["panels"], -v["step_us"])
            )
    finally:
        eyes.close()
    output = args.report or args.out / "resolution.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
