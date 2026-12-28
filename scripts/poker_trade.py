"""Independent comparison of the more forgiving transfer and faster concealment trace."""

import argparse
import json
from multiprocessing import get_context

import numpy as np
from poker_play import OUT, material, verify
from poker_robust import CONTROL, read, start

policies = [CONTROL, CONTROL.with_name("poker_gentle.npz")]


def init():
    global drives, m
    drives = [read(p) for p in policies]
    for key in drives[0]:
        if key != "cmd":
            np.testing.assert_array_equal(drives[0][key], drives[1][key])
    m = material(drives[0])


def score(row):
    tests = []
    for a in drives:
        q = start(a, row[None])[0, 1:37]
        r, _ = verify({**a, "q": q}, m, observe=False)
        tests.append(
            [
                r["passed"],
                r["normal_n_peak"],
                r["pinch_passed"],
                r["strict_coverage"],
                r["initial_overlap_mm"],
            ]
        )
    return tests


def run(n, seed, jobs):
    rng = np.random.default_rng(seed)
    rows = rng.uniform(-0.2, 0.2, (n, 2))
    with get_context("spawn").Pool(jobs, initializer=init) as pool:
        v = np.array(pool.map(score, rows))
    init()
    res = {"n": n, "seed": seed, "width_mm": 0.2}
    assert v[:, :, -1].max() < 1e-4
    for i, a in enumerate(drives):
        r, _ = verify(a)
        assert r["passed"]
        res[policies[i].stem] = {
            "success": int(v[:, i, 0].sum()),
            "nominal": r,
            "force_percentiles": np.percentile(v[:, i, 1], [25, 50, 75]).tolist(),
        }
    res["paired_pp"] = np.percentile(
        100 * rng.choice(v[:, 1, 0] - v[:, 0, 0], (10000, n)).mean(1), [2.5, 97.5]
    ).tolist()
    np.savez_compressed(
        OUT / "trade.npz",
        offsets_mm=rows,
        stats=v,
        columns=["passed", "peak_n", "pinch", "cover", "initial_overlap_mm"],
    )
    (OUT / "trade.json").write_text(json.dumps(res, indent=2) + "\n")
    print(v[:, :, 0].sum(0), np.median(v[:, :, 1], axis=0), res["paired_pp"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in {"n": 192, "seed": 1935621, "jobs": 10}.items():
        ap.add_argument("--" + k, default=v, type=int)
    run(**vars(ap.parse_args()))
