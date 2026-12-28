"""Evaluate the same coin displacements before and after training for robustness."""

import argparse
import json
import multiprocessing as mp

import numpy as np
from trick_eval import TRACK, play
from tricks import LOCAL, OUT, specimen


def start():
    global model, policies
    model = specimen("walk")
    policies = []
    for file in ("walk_prior.npz", "stage_walk.npz"):
        with np.load(TRACK / file) as f:
            policies.append((f["q"], f["ctrl"]))
    np.testing.assert_array_equal(policies[0][0], policies[1][0])


def evaluate(offset):
    stats = []
    for q, u in policies:
        v = q.copy()
        v[22:25] += 0.001 * offset @ LOCAL[:2]
        r, _ = play("walk", model, (v, u))
        intact = np.minimum.accumulate([a["passed"] for a in r["transfer"]])
        stats.append(
            [
                r["passed"],
                *intact,
                r["end_error_mm"],
                r["span_mm_final500"][0],
                r["max_joint_speed_ratio"],
                r["initial_overlap_mm"],
            ]
        )
    return stats


def run(n, jobs, seed):
    offsets = np.random.default_rng(seed).uniform(-0.2, 0.2, (n, 2))
    with mp.get_context("spawn").Pool(jobs, initializer=start) as pool:
        v = np.array(pool.map(evaluate, offsets))
    report = {"n": n, "seed": seed, "halfwidth_mm": 0.2}
    for k, label in enumerate(["before", "after"]):
        a = v[:, k]
        report[label] = {
            "total_passed": int(a[:, 0].sum()),
            "at_finger": a[:, 1:8].sum(0).astype(int).tolist(),
            "initial_overlap_max_mm": float(a[:, -1].max()),
        }
    delta = v[:, 1, 0] - v[:, 0, 0]
    report["paired_bootstrap_pp"] = np.percentile(
        100.0 * np.random.default_rng(seed + 25).choice(delta, (10000, n)).mean(1),
        [2.5, 97.5],
    ).tolist()
    print(report, flush=True)
    np.savez_compressed(
        OUT / "walk_pairs.npz",
        offsets_mm=offsets,
        summary=v,
        columns=[
            "passed",
            "index",
            "middle",
            "ring",
            "pinky",
            "ring_back",
            "middle_back",
            "index_back",
            "error_mm",
            "span_mm",
            "speed_ratio",
            "overlap_mm",
        ],
    )
    (OUT / "walk_pairs.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {"n": 128, "jobs": 6, "seed": 781539}.items():
        ap.add_argument("--" + k, default=v, type=int)
    run(**vars(ap.parse_args()))
