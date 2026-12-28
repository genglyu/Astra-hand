"""Replay the optional property memory one tick at a time from saved sensors.

Input is the same compressed, already gated image fit used by the batch
score. This measures the cost of the extra memory only. It excludes the
controller, image processing, capture and transport.
"""

import json
import platform
from time import perf_counter_ns

import numpy as np
from check_properties import load_trial, predictions
from dataset import REPORT
from monitor import Monitor, load
from property_filter import (
    CLOCK,
    STAGE,
    PropertyMemory,
    combine,
    evidence,
    load_weights,
)
from turn_sense import LAG, REVISE


def test():
    d = load_trial()
    y = predictions(d)
    x, valid = evidence(y, d.data["d"])
    estimate, chosen = combine(x, load_weights()[STAGE])
    sign = np.where(valid, chosen, 0)
    assets = load()
    active = np.zeros_like(valid)
    online = np.zeros_like(sign)
    times = np.zeros_like(valid, dtype=float)
    observed = np.full_like(estimate, np.nan, dtype=float)
    for n in range(d.n):
        memory = PropertyMemory()
        for r in range(3):
            reader = Monitor(assets, repeat=r > 0)
            idx = 3 * n + r
            for i, t in enumerate(CLOCK):
                packet = {}
                if not i % 2:
                    packet = {
                        "exposure": t - LAG,
                        "px": d.data["px"][idx, i // 2].reshape(2, 2),
                    }
                reader.sensor.update(
                    t, d.data["q"][idx, i], d.data["u"][idx, i], **packet
                )
                actor = d.data["d"][idx, int(i >= REVISE)]
                start = perf_counter_ns()
                result = memory.update(reader, t, actor)
                times[n, r, i] = (perf_counter_ns() - start) * 0.001
                if result is not None:
                    active[n, r, i] = True
                    offset = result["offset_mm"]
                    observed[n, r, i] = [result["mass_g"], offset, result["friction"]]
                    if offset is not None:
                        online[n, r, i] = np.sign(offset)
        if (n + 1) % 48 == 0:
            print(n + 1, d.n, flush=True)
    target = np.sign(d.z[::3, 1, None, None])
    mistake = online * target < 0
    result = {
        "machine": platform.machine(),
        "numpy": np.__version__,
        "placements": d.n,
        "ticks": int(times.size),
        "eligible": int(active.sum()),
        "signed_ticks": int(np.count_nonzero(online)),
        "placements_reporting": int((online != 0).any((1, 2)).sum()),
        "placements_ever_wrong": int(mistake.any((1, 2)).sum()),
        "eligible_changed": int((active != valid).sum()),
        "sign_changed": int((online != sign).sum()),
        "max_difference_on_common_outputs": np.nanmax(
            np.where(valid[..., None], np.abs(estimate - observed), np.nan),
            axis=(0, 1, 2),
        ).tolist(),
        "timing_unit": "microseconds, PropertyMemory.update only",
        "percentiles": [50, 90, 99, 100],
        "all_updates": np.percentile(times, [50, 90, 99, 100]).round(3).tolist(),
        "reportable_updates": np.percentile(times[active], [50, 90, 99, 100])
        .round(3)
        .tolist(),
    }
    (REPORT / "property_replay.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    test()
