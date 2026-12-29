"""Old controller comparators on the exact new seeds."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_probe_data import split
from thumb_timing_data import write_csv
from thumb_timing_live import run


def compare(c):
    return [run(c, p) for p in ("outer", "timed", "outer_timed")]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        write_csv(
            Path(sys.argv[1]),
            [r for batch in pool.map(compare, split("test", 32)) for r in batch],
        )
