"""Full factorial replay. Bit order: wind, displacement, attitude, material."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_attention_stats import read
from thumb_probe_live import run
from thumb_timing_data import write_csv


def branch(job):
    old, mask = job
    r = run((mask, int(old["seed"]), 1, old["mode"]), "shifted")
    if mask == 15:
        for k, v in r.items():
            if k != "group":
                assert ("" if v is None else str(v)) == old[k], (k, v, old[k])
    return {
        k: r[k]
        for k in (
            "seed",
            "mode",
            "group",
            "passed",
            "safe",
            "turn",
            "solo",
            "stable",
            "frames",
            "pulse",
            "launched",
            "offset_mm",
            "degrees",
            "other_peak_n",
        )
    }


if __name__ == "__main__":
    old = [
        r
        for r in read(Path("reports/pen/thumb_probe/shifted.csv"))
        if r["stress"] == "normal" and r["group"] == "mix"
    ]
    assert len(old) == 128 and sum(int(r["passed"]) for r in old) == 31
    with ProcessPoolExecutor(4) as pool:
        results = []
        for mask in [*reversed(range(16)), 31, 47, 79]:
            rows = list(pool.map(branch, [(r, mask) for r in old]))
            print(
                mask,
                *[
                    sum(r[k] for r in rows)
                    for k in ["passed", "solo", "turn", "stable", "launched"]
                ],
                flush=True,
            )
            results.extend(rows)
    write_csv(Path(sys.argv[1]), results)
