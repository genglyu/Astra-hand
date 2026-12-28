"""Held-out paired trials. Both cards move together by the same in-plane displacement."""

import argparse
import json
import multiprocessing as mp
from time import monotonic

import numpy as np
from poker_play import OUT, material, verify
from poker_robust import CONTROL, PRIOR, read, start

FIELDS = [
    "passed",
    "grip",
    "projection",
    "any_dual_hold",
    "peak_speed_ratio",
    "outline_mm",
    "depth_mm",
    "normal_deg",
    "span_mm",
    "peak_sat_overlap_mm",
    "initial_overlap_mm",
]


def setup():
    global policies, m
    policies = [read(p) for p in (PRIOR, CONTROL.with_name("poker_first.npz"), CONTROL)]
    for key in policies[0]:
        if key != "cmd":
            for source in policies[1:]:
                np.testing.assert_array_equal(policies[0][key], source[key])
    m = material(policies[0])


def evaluate(row):
    results = []
    for a in policies:
        q = start(a, row[None])[0, 1:37]
        r, _d = verify({**a, "q": q}, m, observe=False)
        results.append(
            [
                r["passed"],
                r["pinch_passed"],
                r["strict_coverage"],
                r["physical_hold"],
                r["peak_speed_ratio"],
                r["min_outline_margin_from_650_ms_mm"],
                r["min_depth_from_650_ms_mm"],
                r["ending_normal_separation_deg"],
                max(r["span_last500_mm"]),
                r["max_card_sat_overlap_mm"],
                r["initial_overlap_mm"],
            ]
        )
    return results


def run(n, seed, width, jobs):
    tic = monotonic()
    rng = np.random.default_rng(seed)
    rows = rng.uniform(-width, width, (n, 2))
    trials = []
    with mp.get_context("spawn").Pool(jobs, initializer=setup) as pool:
        for i, result in enumerate(pool.imap(evaluate, rows)):
            trials.append(result)
            if i % 16 == 15:
                print(
                    i + 1,
                    round(monotonic() - tic, 2),
                    np.array(trials)[:, :, :2].sum(0).ravel(),
                    flush=True,
                )
    v = np.asarray(trials)
    assert v[:, :, -1].max() < 0.0001
    info = {"n": n, "seed": seed, "half_width_mm": width}
    for i, key in enumerate(["before", "first", "after"]):
        s = v[:, i]
        info[key] = {k: int(s[:, j].sum()) for j, k in enumerate(FIELDS[:4])}
    change = v[:, -1, 0] - v[:, 0, 0]
    info["first_vs_after_paired_pp"] = np.percentile(
        rng.choice(v[:, -1, 0] - v[:, 1, 0], (10000, n)).mean(1) * 100, [2.5, 97.5]
    ).tolist()
    info["difference_pp"] = float(change.mean() * 100)
    info["paired_bootstrap_pp"] = np.percentile(
        rng.choice(change, (10000, n)).mean(1) * 100, [2.5, 97.5]
    ).tolist()
    info["win_tie_loss"] = [
        int(np.sum(x)) for x in (change > 0, change == 0, change < 0)
    ]
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "pairs.npz", offsets_mm=rows, stats=v, columns=FIELDS)
    (OUT / "pairs.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {"n": 192, "seed": 752470, "width": 0.20, "jobs": 8}.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    run(**vars(ap.parse_args()))
