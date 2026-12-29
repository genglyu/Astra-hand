"""Paired index-target error trials from identical pre-launch observations."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_reseat_data import MODES, Sense, motion, reference, trial
from thumb_timing_data import visual, write_csv

OFFSETS = (0, -200, 200, -600, 600)
SPLITS = {"train": (5800000, 288), "cal": (5810000, 96), "test": (5820000, 160)}


def cases(split):
    start, n = SPLITS[split]
    for i in range(n):
        yield start + i, ("draft", "mix")[i % 2], MODES[(i // 2) % 4]


def simulate(case, sub, offset):
    seed, group, mode = case
    sensor = Sense(
        seed, mode, reference(0), stress="start" if group == "mix" else "normal"
    )
    u = motion(0, 0).copy()
    u[110:143, 6] += offset * 1e-6
    result, tr = trial(("refined", group, seed, sub, -1), True, targets=u, servo=sensor)
    e = sensor.estimate
    features = np.r_[e.pre(), e.force[30:110].reshape(8, 10).mean(1)]
    r = {
        "seed": seed,
        "group": group,
        "mode": mode,
        "sub": sub,
        "urad": offset,
        **{
            k: result[k]
            for k in (
                "safe",
                "turn",
                "solo",
                "stable",
                "passed",
                "degrees",
                "coast_deg",
                "speed_ratio",
                "depth_mm",
            )
        },
    }
    return r, features, tr["q"][90 * sub], tr["q"][110 * sub]


def collect(job):
    case, sub = job
    rows = []
    for v in OFFSETS:
        row, x, q, pre = simulate(case, sub, v)
        if not rows:
            prefix = np.r_[x, q, pre]
        else:
            np.testing.assert_array_equal(prefix, np.r_[x, q, pre])
        rows.append(row)
    return rows, x, q


def photo(job):
    seed, q = job
    return visual(q, seed + 8100000)


def run(folder, split, sub):
    items = list(cases(split))
    with ProcessPoolExecutor(12) as pool:
        rows, x, q = zip(*pool.map(collect, [(c, sub) for c in items]))
    with ProcessPoolExecutor(2) as pool:
        pixels = np.array(
            list(pool.map(photo, [(c[0], z) for c, z in zip(items, q, strict=True)])),
            float,
        )
    assert np.isfinite(pixels).all()
    pixels[:, 2] = (pixels[:, 2] + 90) % 180 - 90
    tag = f"{split}_{sub}"
    np.savez_compressed(folder / f"{tag}.npz", x=x, rgb=pixels)
    flat = [r for block in rows for r in block]
    write_csv(folder / f"{tag}.csv", flat)
    print(
        tag,
        len(flat),
        np.sum([[r["passed"] for r in block] for block in rows], axis=0),
        flush=True,
    )


def interior(job):
    return simulate(*job)[0]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    if "--scan" in sys.argv:
        jobs = [
            (case, sub, v)
            for case in cases("test")
            if case[0] in (5820017, 5820154)
            for sub in (1, 2, 4)
            for v in range(-600, 601, 10)
        ]
        with ProcessPoolExecutor(12) as pool:
            write_csv(folder / "scan.csv", list(pool.map(interior, jobs)))
        sys.exit()
    if "--interior" in sys.argv:
        jobs = [
            (case, sub, v)
            for sub in (1, 2, 4)
            for case in cases("test")
            for v in (-100, 100)
        ]
        with ProcessPoolExecutor(12) as pool:
            write_csv(folder / "interior.csv", list(pool.map(interior, jobs)))
        sys.exit()
    for tag in sys.argv[2:]:
        split, step = tag.split("_")
        run(folder, split, int(step))
