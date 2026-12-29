"""New seeds. Can a supervisor distinguish restored support from continuing disagreement?"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_probe_data import split
from thumb_probe_live import run
from thumb_timing_data import write_csv

MODES = ("mute96", "mute104", "mute107", "mute125", "miss", "heavy", "lightweight")


def work(tags=MODES):
    return [
        ((g, s + 100000, b, mode), tag)
        for g, s, b, mode in split("stress", 2)
        for tag in tags
    ]


def pair(job):
    c, tag = job
    return [run(c, name, tag, log_support=True) for name in ("shifted", "recheck")]


if __name__ == "__main__":
    jobs = work(("absent", "conflict")) if "--absence" in sys.argv else work()
    with ProcessPoolExecutor(3) as pool:
        write_csv(Path(sys.argv[1]), [r for rows in pool.map(pair, jobs) for r in rows])
