"""Warm host wall time of just the two local decisions, including feature construction."""

import csv
import time
from pathlib import Path

import numpy as np
from thumb_reliable import model
from thumb_reliable_data import prefix
from thumb_reliable_drift import Adaptive, detector
from thumb_reliable_fit import errors


def benchmark():
    case = ("draft", 1801000, 1)
    q, _ = prefix(case)
    enc = np.rint((q * 1e6 + errors("both", case[1])) / 100).astype(np.int32) * 100
    rows = []
    for _ in range(2100):
        skill = Adaptive()
        for ms, row in enumerate(enc, 1):
            if ms in (100, 350):
                start = time.perf_counter_ns()
                skill.sample(ms, row)
                rows.append(time.perf_counter_ns() - start)
            else:
                skill.sample(ms, row)
    timings = np.asarray(rows).reshape(-1, 2)[100:] / 1000
    for i, ms in enumerate((100, 350)):
        median, p99, peak = np.percentile(timings[:, i], [50, 99, 100])
        yield {
            "ms": ms,
            "n": len(timings),
            "median_us": median,
            "p99_us": p99,
            "peak_us": peak,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    output = parser.parse_args().path
    print(
        "array bytes", sum(v.nbytes for m in (model(), detector()) for v in m.values())
    )
    rows = list(benchmark())
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
