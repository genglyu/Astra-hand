"""Keep 1 ms decisions fixed. Vary only the physical step, with the encoder loop still active."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_attention_stats import read
from thumb_reseat_data import MODES, Sense, motion, reference, trial
from thumb_timing_data import write_csv


def replay(job):
    old, sub = job
    seed, k, a = map(int, (old["seed"], old["move"], old["launch"]))
    sensor = Sense(seed, MODES[seed % 4], reference(k), stress="start")
    r, tr = trial(
        ("refined", "mix", seed, sub, -1), True, targets=motion(k, a), servo=sensor
    )
    if sub == 1:
        assert int(old["passed"]) == r["passed"]
    return {
        "seed": seed,
        "policy": old["policy"],
        "substeps": sub,
        "move": k,
        "launch": a,
        **{f: r[f] for f in ["passed", "safe", "solo", "turn", "stable"]},
        "y_mm": tr["q"][110 * sub, 23] * 1000,
        "vy": tr["v"][110 * sub - 1, 23] * 1000,
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    jobs = [
        (x, b)
        for x in read(folder / "policies.csv")
        if x["set"] == "fresh" and x["policy"] in ("request", "still_request")
        for b in (1, 2, 4)
    ]
    with ProcessPoolExecutor(14) as pool:
        rows = list(pool.map(replay, jobs))
    write_csv(folder / "replay.csv", rows)
