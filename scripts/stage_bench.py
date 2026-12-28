"""Small input-displacement tests of fixed choreographies. No selection of successful repeats."""

import argparse
import json
import multiprocessing as mp
from time import monotonic

import numpy as np
from snap import OUT as SNAP
from snap_play import CONTROL, material
from snap_play import play as snap_play
from trick_eval import load, play
from tricks import LOCAL, OUT, TASKS, specimen


def simulate(job):
    kind, rows = job
    if kind == "snap":
        with np.load(CONTROL) as f:
            scene = dict(f)
        m = material(scene)
        q = scene["q"]
        plane = scene["R"][:, :2].T
    else:
        m = specimen(kind)
        q, drive = load(kind)
        plane = LOCAL[:2] if kind == "walk" else np.eye(3)[1:]
    results = []
    for offset in rows:
        u = q.copy()
        for start in range(22, len(u), 7):
            u[start : start + 3] += offset @ plane * 0.001
        if kind == "snap":
            r, _data = snap_play({**scene, "q": u}, observe=False, m=m)
            out = [
                r["passed"],
                r["motion_passed"],
                r["initial_overlap_mm"],
                r["peak_speed_ratio"],
                max(r["span_last500_mm"]),
            ]
        else:
            r, _data = play(kind, m, (u, drive))
            out = [
                r["passed"],
                r["motion_passed"],
                r["initial_overlap_mm"],
                r["max_joint_speed_ratio"],
                max(r["span_mm_final500"]),
            ]
        results.append(out)
    return np.array(results)


def benchmark(n, jobs, seed, amplitude):
    tic = monotonic()
    rows = np.random.default_rng(seed).uniform(-amplitude, amplitude, (n, 2))
    with mp.get_context("spawn").Pool(jobs) as pool:
        result = {}
        for k in (*TASKS, "snap"):
            trials = pool.map(
                simulate, [(k, chunk) for chunk in np.array_split(rows, jobs)]
            )
            s = np.vstack(trials)
            summary = {
                "n": n,
                "seed": seed,
                "offset_mm": amplitude,
                "passed": int(s[:, 0].sum()),
                "initial_overlap_mm": float(s[:, 2].max()),
                "condition": "dual pinch and held; no camera threshold"
                if k == "snap"
                else "stage physics and hold including effort and speed limits",
            }
            result[k] = summary
            print(k, round(monotonic() - tic, 2), summary, flush=True)
            folder = SNAP if k == "snap" else OUT
            np.savez_compressed(
                folder / f"{k}_perturbation.npz",
                offset_mm=rows,
                stats=s,
                columns=["passed", "motion", "initial_mm", "speed_ratio", "span_mm"],
            )
    (OUT / "robustness.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seed", type=int, default=670126)
    p.add_argument("--amplitude", type=float, default=0.2)
    x = p.parse_args()
    benchmark(x.n, x.jobs, x.seed, x.amplitude)
