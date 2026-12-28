"""Export a bounded correction using the published two-finger policy as a reference."""

import argparse
from pathlib import Path

import numpy as np
from spin_balance import CENTER, FEATURE, FOLDER, HIGH, LOW, SCALE, config


def build(seed, index, path):
    net = dict(np.load(config(2)))
    coef = np.load(FOLDER / f"decide{seed}.npz")["coef"][index]
    net.pop("rule")
    net.update(
        feedback=coef,
        feedback_center=CENTER,
        feedback_scale=SCALE,
        feedback_fields=FEATURE,
        feedback_seed=seed,
        feedback_index=index,
        lo=LOW,
        hi=HIGH,
    )
    np.savez_compressed(path, **net)
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=64803)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", type=Path, default=FOLDER / "feedback.npz")
    args = p.parse_args()
    build(args.seed, args.index, args.out)
