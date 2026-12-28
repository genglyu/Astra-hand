"""Evaluate a small Y-offset grid under both controllers; keep nominal recordings."""

import json

from demo import OUT, model, simulate

m = model()
results = []
for task in ("flip", "charge"):
    for adaptive in (False, True):
        for offset in (-1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0):
            metrics, _ = simulate(task, m, offset, adaptive)
            results.append(metrics)
            print(
                task,
                adaptive,
                offset,
                metrics["passed"],
                round(metrics["turns"], 3),
                round(metrics["max_joint_speed_ratio"], 3),
                round(metrics["min_projection"], 3),
                flush=True,
            )
(OUT / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
for task in ("charge", "flip"):
    for mode in (False, True):
        scores = [
            r["passed"] for r in results if r["task"] == task and r["adaptive"] == mode
        ]
        print(task, "adaptive" if mode else "fixed", sum(scores), "/", len(scores))
if not all(r["passed"] for r in results if r["adaptive"]):
    raise SystemExit("Adaptive regression failed; see outputs/sweep.json")
