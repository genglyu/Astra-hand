"""Replay the same images twice, once with capture timestamps, once with a hidden extra delay."""

import json

import numpy as np
from sight import SETUPS, exposures
from sight_eval import DEST, TICKS, dataset, infer


def run():
    train = dataset("fit")
    m, h, y = dataset("test")
    for t in TICKS:
        correct = exposures(SETUPS["late50"], t)[2]
        assumed = exposures(SETUPS["mono50"], t)[2]
        np.testing.assert_array_equal(correct, assumed - 20)
    ix = np.maximum(0, np.arange(m.shape[1]) - 2)
    late, _ = infer(train, (m, h, y), "late50")
    bad, _ = infer(train, (m[:, ix], h[:, ix], y), "mono50")
    result = {
        "episodes": len(m),
        "delay_ms": 40,
        "reported_ms_if_timestamps_wrong": 20,
        "correct": late["now"],
        "mistimed": bad["now"],
    }
    result["mistimed"]["actual_age_ms"] = result["correct"]["age_ms"]
    result["mistimed"]["assumed_age_ms"] = result["mistimed"].pop("age_ms")
    print(
        "With accurate and inaccurate timestamps", late["now"]["mm"], bad["now"]["mm"]
    )
    (DEST / "timestamp.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
