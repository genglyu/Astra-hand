"""Independent executions, including sensor requests, on a second fresh seed panel."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_attention_trials import cases, run


def pair(case):
    before, base = run(case, "C")
    after, new = run(case, "band")
    np.testing.assert_array_equal(before.snapshot, after.snapshot)
    assert before.frames == 1 and after.frames in (0, 1)
    if after.frames:
        np.testing.assert_array_equal(before.image, after.image)
    if before.local.action == after.local.action:
        assert base == new
    return [
        {
            **{k: v for k, v in r.items() if k not in ("writes", "closed")},
            "policy": name,
            "action": d.local.action,
            "frames": d.frames,
            "writes": d.seq,
            "closed": r["closed"],
            "sum_ip": sum(d.local.sums[9::5]),
        }
        for d, r, name in [(before, base, "C"), (after, new, "band")]
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", default=6, type=int)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool, args.out.open("w", newline="") as f:
        for i, rows in enumerate(pool.map(pair, cases(1500000, 256))):
            if i == 0:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
            w.writerows(rows)
            if i % 150 == 0:
                print(i, flush=True)
                f.flush()
