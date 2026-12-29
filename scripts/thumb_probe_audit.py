"""Post-run physical audit only. No contact labels or true poses reach the launch tree."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_probe import PULSES, choose_pulse, command, model
from thumb_probe_data import split
from thumb_probe_trials import Sense
from thumb_timing_data import SCALE, write_csv
from thumb_trials import trial


def audit(c):
    g, s, b, mode = c
    m = model()

    def simulate(a, probe):
        sensor = Sense(s, mode, m["ref" if probe else "rest"])
        _, tr = trial(
            ("refined", g, s, b, -1),
            True,
            targets=command(a, probe) / SCALE,
            servo=sensor,
        )
        return tr, sensor.estimate

    rest, _ = simulate(int(m["fixed"]), False)
    ref, est = simulate(int(m["fixed"]), True)
    idx = choose_pulse(m["launch"], est.pre())
    actual = ref if idx == int(m["fixed"]) else simulate(idx, True)[0]
    assert np.array_equal(ref["q"][: 110 * b], actual["q"][: 110 * b])

    def metrics(tr):
        f = tr["load"][110 * b : 180 * b, 1]
        steps = np.flatnonzero(f > 0.005)
        return [
            round(f.sum() / b, 6),
            (110 + (steps[-1] + 1) / b) if steps.size else None,
            round(tr["rotation"][180 * b], 6),
        ]

    dx = ref["q"][: 110 * b, 4] - rest["q"][: 110 * b, 4]
    return {
        "group": g,
        "seed": s,
        "substeps": b,
        "mode": mode,
        "pulse": idx,
        "command_retreat_ms": PULSES[idx][1],
        "max_ip_change_urad": round(abs(dx).max() * 1e6, 3),
        **{
            f"{name}_{k}": x
            for name, tr in [("fixed", ref), ("adaptive", actual)]
            for k, x in zip(
                ("impulse_mNs", "release_ms", "rotation180_deg"),
                metrics(tr),
                strict=True,
            )
        },
    }


if __name__ == "__main__":
    from thumb_attention_stats import read
    from thumb_probe_delay import branch

    folder = Path(sys.argv[1])
    shifted = read(folder / "shifted.csv")
    jobs = [
        (c, int(r["pulse"]), 0)
        for c, r in zip(split("test", 32), shifted[:768], strict=True)
        if int(r["delay"])
    ]
    with ProcessPoolExecutor(4) as pool:
        write_csv(folder / "unshifted.csv", list(pool.map(branch, jobs)))
        write_csv(folder / "contact.csv", list(pool.map(audit, split("test", 6))))
