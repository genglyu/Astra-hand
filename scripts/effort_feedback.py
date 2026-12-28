"""Re-evaluate the same apple placements with a marker-based optical stop decision."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from effort_eval import FINGERS, OUT, initialize, paired, summarize, trial
from roles import evaluate


def feedback(jobs, yaw=True):
    source = "apple_yaw.json" if yaw else "apple_paired.json"
    dest = "apple_feedback.json" if yaw else "apple_paired_feedback.json"
    src = json.loads((OUT / source).read_text())
    rows = src["trials"]["economy"]
    tests = [
        ("apple", "economy", *case, src["seed"] * 1000 + i)
        for i, case in enumerate(src["params"])
    ]
    with ProcessPoolExecutor(
        jobs, initializer=initialize, initargs=("apple", ["economy"])
    ) as pool:
        trace = list(pool.map(trial, tests, chunksize=2))
    report = {
        "seed": src["seed"],
        "params_source": source,
        "n": len(rows),
        "summary": summarize(trace),
        "paired": paired(rows, trace),
        "trials": trace,
    }
    (OUT / dest).write_text(json.dumps(report, indent=1) + "\n")
    print(
        "Camera",
        len(rows),
        report["summary"]["passed"],
        report["summary"]["retained"],
        report["summary"]["positive_work_j"],
        flush=True,
    )


def interventions(jobs):
    tests = [
        (kind, "economy", group, early)
        for kind in ("apple", "ball")
        for group, early in [((), False)]
        + [((f,), early) for early in (False, True) for f in FINGERS]
    ]
    out = {"apple": {}, "ball": {}}
    with ProcessPoolExecutor(jobs) as pool:
        for k, version, name, r in pool.map(evaluate, tests):
            out[k][name] = r
            print(
                k,
                name,
                round(r["result"]["turns"], 3),
                r["result"]["passed"],
                flush=True,
            )
    (OUT / "roles.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--roles-only", action="store_true")
    opt = p.parse_args()
    interventions(opt.jobs)
    if not opt.roles_only:
        feedback(opt.jobs)
        feedback(opt.jobs, False)
