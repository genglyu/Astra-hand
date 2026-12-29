"""Online verification: exit before turning or before lifting when the evidence suffices."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from thumb_attention_stats import read
from thumb_inspect_chain import simulate
from thumb_inspect_eye import Eye, pixels
from thumb_inspect_review import route, valid
from thumb_timing_data import write_csv


@lru_cache
def camera():
    return Eye()


class Monitor:
    def __init__(self, seed, screen):
        self.seed = seed
        self.screen = screen
        self.views = {}

    def expose(self, state, t):
        self.views[t] = pixels(camera().frame(state, self.screen, [7980, self.seed, t]))

    def done(self, pads, t):
        if t == 100 and pads[100]:
            return False
        if t == 610 and pads[600] and pads[610] and not valid(*self.views[600]):
            return False
        self.decision, self.frames, self.stop = route(
            pads, self.views.get(600), self.views.get(1710)
        )
        assert self.stop == t and self.frames == len(self.views)
        return True


def verify(old):
    seed, screen = int(old["seed"]), int(old["screen"])
    monitor = Monitor(seed, screen)
    row, _ = simulate((old["group"], seed, 1), online=monitor)
    t = monitor.stop
    pinch = int(row[f"pinch{t}"] and row[f"drift{t}"] <= 4)
    within = int(
        row[f"speed{t}"] <= 1
        and row[f"range{t}"] <= 1e-6
        and row[f"torque{t}"] <= 1
        and row[f"depth{t}"] < 2
    )
    seen = int(monitor.decision in ("head", "lift"))
    live = {
        "seed": seed,
        "group": old["group"],
        "screen": screen,
        "spin": row["passed"],
        "decision": monitor.decision,
        "frames": monitor.frames,
        "lift": int(t == 1710),
        "ms": t,
        "seen": seen,
        "pinch": pinch,
        "within": within,
        "complete": int(row["passed"] and seen and pinch and within),
    }
    assert {k: str(v) for k, v in live.items()} == old, (live, old)
    return live


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(verify, read(folder / "review.csv")))
    write_csv(folder / "live.csv", rows)
