"""Secondary experiment, with the original launch and observation trees frozen."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_probe_data import split
from thumb_probe_live import STRESS, run
from thumb_timing_data import write_csv


def execute(pair):
    c, v = pair
    return run(c, "shifted", v)


if __name__ == "__main__":
    jobs = [(c, "normal") for c in split("test", 32)] + [
        (c, v) for c in split("stress", 3) for v in STRESS
    ]
    with ProcessPoolExecutor(3) as pool:
        rows = []
        for i, r in enumerate(pool.map(execute, jobs)):
            rows.append(r)
            if i % 100 == 0:
                print(i, flush=True)
        write_csv(Path(sys.argv[1]), rows)
