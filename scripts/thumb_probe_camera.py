"""Fit a causal one-frame scheduler with independent catch predictions and compulsory reviews."""

import sys
from pathlib import Path

import numpy as np
from thumb_attention_stats import read
from thumb_probe import CATCHES, SLOTS, alarm, evidence
from thumb_probe_data import split
from thumb_timing import image_input
from thumb_timing_fit import fit_choices, infer, schedule


def fit(folder):
    m = dict(np.load(folder / "tree.npz"))
    d = np.load(folder / "sensors.npz")
    work = split("dev", 32) + split("val", 12)
    n = len(split("dev", 32))
    r = read(folder / "catches.csv")
    assert [(int(x["seed"]), int(x["action"])) for x in r] == [
        (s, a) for a in reversed(CATCHES) for _, s, _, _ in work
    ]
    y = np.array([int(x["passed"]) for x in r]).reshape(4, -1)[::-1].T
    print("validation fixed and best available", y[n:].sum(0), y[n:].max(1).sum())
    z = d["pad"]
    enc = [evidence(d["enc"], z, t) for t in (*SLOTS, 370)]
    rgb = [image_input(x) for x in d["rgb"].transpose(1, 0, 2)]
    compulsory = np.array(
        [next((i for i, t in enumerate(SLOTS) if alarm(t, f)), -1) for f in z]
    )
    best = None
    for only in (True, False):
        for leaf in (4, 16):
            choices, a = fit_choices(enc, rgb, y, n, only, leaf)
            hit = y[np.arange(len(y))[:, None], a]
            print("validation", only, leaf, hit[n:].sum(0))
            for size in (24, 60, 120):
                for depth in (1, 2, 3):
                    for cost in (0.005, 0.015, 0.03, 0.06):
                        gates, slot = schedule(enc, hit, n, cost, size, depth)
                        chosen = np.where(compulsory >= 0, compulsory, slot)
                        passed = hit[np.arange(n, len(y)), chosen[n:]].sum()
                        frames = (
                            (chosen >= 0).astype(int)
                            + ((slot >= 0) & (slot < compulsory))
                        )[n:].sum()
                        score = (passed - 0.03 * frames, passed, -frames)
                        if best is None or score > best[0]:
                            best = (
                                score,
                                {**choices, **gates},
                                a,
                                slot,
                                (only, leaf, size, depth, cost),
                            )
    score, weights, a, slot, config = best
    print(
        "chosen",
        score,
        config,
        "voluntary",
        np.bincount(slot[n:] + 1),
        "mandatory",
        np.bincount(compulsory[n:] + 1),
    )
    # Training rows use out-of-fold choices. Compare final trees on validation only.
    for j, (idx, act) in enumerate(
        infer(weights, [x[n:] for x in enc], [x[n:] for x in rgb]), start=n
    ):
        assert slot[j] == idx and act == [CATCHES[i] for i in a[j]]
    return {**m, **weights}


if __name__ == "__main__":
    np.savez_compressed(sys.argv[2], **fit(Path(sys.argv[1])))
