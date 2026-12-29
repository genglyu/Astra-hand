"""Matched postponements. Keep the 1150 ms deadline and all of the servo feedback."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_margin_data import cases
from thumb_reseat_data import Sense, motion, reference, trial
from thumb_timing_data import write_csv


def delay(job):
    (seed, group, mode), sub = job
    rows = []
    base = motion(0, 0)
    for ms in (0, 1, 5, 10, 20, 40):
        sensor = Sense(
            seed, mode, reference(0), stress="start" if group == "mix" else "normal"
        )
        u = base.copy()
        u[110 + ms :] = base[110 : len(u) - ms]
        u[110 : 110 + ms] = u[109]
        r, tr = trial(
            ("refined", group, seed, sub, -1),
            True,
            targets=u,
            servo=sensor,
            coast_delay_ms=ms,
        )
        if ms == 0:
            prefix = tr["q"][: 110 * sub + 1]
        else:
            np.testing.assert_array_equal(prefix, tr["q"][: 110 * sub + 1])
        support = tr["load"][109 * sub : (110 + ms) * sub, 0]
        pad = sensor.estimate.force
        rows.append(
            dict(
                seed=seed,
                group=group,
                sub=sub,
                delay_ms=ms,
                sustained=int(support.min() > 0.005),
                measured=int(pad[91 + ms : 111 + ms].mean() > 0.08),
                dy_mm=round((tr["q"][(110 + ms) * sub, 23] - prefix[-1, 23]) * 1000, 6),
                **{k: r[k] for k in ("safe", "turn", "solo", "stable", "passed")},
            )
        )
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with ProcessPoolExecutor(8) as pool:
        for sub in (1, 2):
            rows = list(pool.map(delay, [(c, sub) for c in cases("test")]))
            write_csv(folder / f"wait_{sub}.csv", [x for block in rows for x in block])
