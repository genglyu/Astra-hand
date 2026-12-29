"""Matched trials on held-out disturbances. Each distinct closed-loop decision gets one RGB sample."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_once import choose, features, load
from thumb_once_camera import Camera, exposure
from thumb_trials import trial


def baseline(case):
    group, seed, sub = case
    row, t = trial(("refined", group, seed, sub, -1), keep=True)
    return row, t["q"][350 * sub].copy()


def replay(args):
    case, grip, snapshot = args
    group, seed, sub = case
    calls = 0

    def at_exposure(q):
        nonlocal calls
        calls += 1
        # Verify that the cached camera exposure corresponds to this physical state.
        np.testing.assert_array_equal(q, snapshot)
        return grip

    result = trial(("refined", group, seed, sub, -1), camera=at_exposure)
    assert calls == 1
    return result


def batches(n, base):
    for sub in (1, 2, 4):
        yield [("still", 0, sub)]
        for group in (
            ("light", "draft", "material", "angle", "position", "pose", "mix")
            if sub == 1
            else ("light", "draft")
        ):
            yield [(group, seed, sub) for seed in range(base, base + n)]


def compare(batch, pool, cam, actions, rules):
    original = list(pool.map(baseline, batch))
    obs = [
        features(exposure(cam, q, seed))
        for (_, q), (_, seed, _) in zip(original, batch, strict=True)
    ]
    jobs = {}
    index = []
    for i, x in enumerate(obs):
        choices = {
            k: choose(rule, x) if k != "fixed" else rule for k, rule in rules.items()
        }
        other = (i + max(1, len(obs) * 2 // 5)) % len(obs)
        choices["shuffled"] = choose(rules["C"], obs[other])
        index.append((choices, other))
        for a in choices.values():
            if a:
                jobs[i, a] = (batch[i], actions[a], original[i][1])
    results = dict(zip(jobs, pool.map(replay, jobs.values()), strict=True))
    rows = []
    for i, (choices, other) in enumerate(index):
        for name, a in choices.items():
            r = original[i][0] if not a else results[i, a]
            src = other if name == "shuffled" else i
            visual = name not in ("A", "fixed")
            x = obs[src] if visual else None
            metrics = [None] * 4 if x is None else x.round(6).tolist()
            rows.append(
                {
                    **r,
                    "policy": name,
                    "action": a,
                    "source_seed": batch[src][1] if visual else None,
                    "frames": int(visual),
                    "cx": metrics[0],
                    "cy": metrics[1],
                    "axis_deg": metrics[2],
                    "scale_px": metrics[3],
                }
            )
    return rows


def run(out, n, jobs, pilot):
    actions, rules = load(pilot=pilot)
    out.mkdir(exist_ok=True, parents=True)
    cam = Camera()
    try:
        with (
            ProcessPoolExecutor(jobs) as pool,
            (out / "trials.csv").open("w", newline="") as f,
        ):
            writer = None
            for batch in batches(n, 753100 if pilot else 834700):
                rows = compare(batch, pool, cam, actions, rules)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(rows[0]), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(
                    batch[0],
                    len(batch),
                    {
                        name: sum(r["passed"] for r in rows if r["policy"] == name)
                        for name in (*rules, "shuffled")
                    },
                    flush=True,
                )
    finally:
        cam.renderer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    run(args.out, args.count, args.jobs, args.pilot)
