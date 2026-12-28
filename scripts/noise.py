"""Fresh paired evaluation of encoder noise augmentation at inference time."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from demo import OUT
from edge import BUNDLE, MIXED, load
from experiment import cases, run_episode, setup
from report import paired

KEYS = ("tuned", "base_low", "mixed_low", "base_high", "mixed_high")


def init():
    global mixed
    setup(BUNDLE)
    mixed = load(MIXED)


def trial(case):
    inputs = case[:-1]
    args = [
        ("tuned", 0.0005, None),
        ("joint", 0.0005, None),
        ("joint", 0.0005, mixed),
        ("joint", 0.002, None),
        ("joint", 0.002, mixed),
    ]
    return [
        run_episode(*inputs, mode, noise, weights=net)[0] for mode, noise, net in args
    ]


def result(rows, seed):
    y = {
        key: np.array([a["passed"] for a in group])
        for key, group in zip(KEYS, zip(*rows))
    }
    rng = np.random.default_rng(12512)
    return {
        "seed": seed,
        "n": len(rows),
        "order": KEYS,
        "model_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [BUNDLE, MIXED]
        },
        "successes": {k: int(v.sum()) for k, v in y.items()},
        "changes": {
            k + "_minus_" + b: paired(y[k], y[b], rng)
            for k, b in [
                ("mixed_low", "base_low"),
                ("mixed_high", "base_high"),
                ("mixed_low", "tuned"),
                ("mixed_high", "tuned"),
            ]
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--seed", type=int, default=94032)
    parser.add_argument("--out", type=Path, default=OUT / "edge")
    opt = parser.parse_args()
    rows = []
    with mp.get_context("spawn").Pool(opt.jobs, initializer=init) as pool:
        for row in pool.imap(trial, cases(opt.seed, opt.n, "varied")):
            rows.append(row)
            if len(rows) % 64 == 0:
                print(len(rows), result(rows, opt.seed)["successes"], flush=True)
    report = result(rows, opt.seed)
    print(json.dumps(report, indent=2))
    opt.out.mkdir(exist_ok=True, parents=True)
    (opt.out / "noise.json").write_text(json.dumps(report, indent=2) + "\n")
    (opt.out / "noise_trials.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
