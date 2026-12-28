"""Measure CPU work on saved sensor packets and check motor command equivalence."""

import argparse
import json
from pathlib import Path
from time import thread_time_ns

import numpy as np
from skill_drive import FingerLoop, Frame
from skill_entry import replay, sha
from skill_exchange import recorded_policy
from skill_gap import Settings
from skill_return import planar, unpack
from skill_world import OUT
from t800_dual import NQ, RH

REPEATS = 4
TRIALS = {
    "continuation_brake": "nominal_servo_return_brake",
    "continuation_random": "random_5270281_servo_return_hold",
}


def logged(root, name):
    return json.loads((root / (name + ".json")).read_text())["report"]


def durations(values):
    return {
        "count": len(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(max(values)),
    }


def measure(report, source):
    score = report["score"]
    times = report["times_ms"]
    with np.load(source) as src:
        q, u, rgb, ms = (src[key] for key in ("qpos", "ctrl", "rgb", "camera_ms"))
        n = round(0.001 / float(src["dt"]))
    for key, v in (("state", q), ("control", u), ("camera", rgb)):
        assert sha(v) == score[key + "_sha256"]
    # None of the routines below receives a free joint or a contact channel.
    encoders = q[:, :NQ].copy()
    result = {"control_sha256": score["control_sha256"]}
    if "left_brake" in report["policy"]:
        settings = Settings(**report["policy"]["left_brake"])
        tick = thread_time_ns()
        fingers = FingerLoop(encoders[0], RH, prepare_brake=True)
        init = (thread_time_ns() - tick) / 1e6
        values = []
        dummy = np.zeros(44)
        for t in range(times["demo_rim"], times["demo_show"], 2):
            sample = encoders[t * n]
            tick = thread_time_ns()
            fingers.advance(sample, dummy, None, settings)
            values.append((thread_time_ns() - tick) / 1e6)
        result["finger_loop"] = {
            **durations(values),
            "init_ms": init,
            "over_2_ms": sum(t > 2 for t in values),
        }
    policy = recorded_policy(report)
    camera = dict(zip(ms.tolist(), rgb, strict=True))
    exposures = []
    for row in report["policy"]["return"] + report["policy"]["demo"]:
        frame = Frame(row["ms"], encoders[row["ms"] * n], camera[row["ms"]])
        trial = {key: row[key] for key in ("stage", "ms", "used_ms")}
        layouts = [("native_ms", unpack), ("cpu_ms", planar)]
        # Alternate processing order to avoid consistently warming one layout.
        trial.update(cpu_ms=[], native_ms=[])
        for repeat in range(REPEATS):
            order = layouts if (len(exposures) + repeat) % 2 else reversed(layouts)
            for key, pixels in order:
                tick = thread_time_ns()
                sample = policy.expose(frame, row["stage"], pixels=pixels)
                trial[key].append((thread_time_ns() - tick) / 1e6)
                assert sample | {"used_ms": row["used_ms"]} == row
        exposures.append(trial)
    result["wrist"] = exposures
    commands = []
    regenerated, ticks, digest = replay(
        policy, encoders, n, ms, rgb, commands=commands, dual=True
    )
    assert (
        regenerated.log == report["policy"]
        and ticks == times
        and digest == report["reference_sha256"]
    )
    inputs = np.repeat(commands, 2 * n, axis=0)
    np.testing.assert_array_equal(inputs, u[:, :44])
    result["hand_sha256"] = sha(inputs)
    result["commands"] = len(commands)
    return result


def check(root, data):
    assert set(data) == set(TRIALS)
    shifts = []
    for name, result in data.items():
        report = logged(root, name)
        times = report["times_ms"]
        assert result["control_sha256"] == report["score"]["control_sha256"]
        assert result["commands"] * 2 == times["end"]
        if "left_brake" in report["policy"]:
            record = result["finger_loop"]
            assert record["count"] * 2 == times["demo_show"] - times["demo_rim"]
            assert 0 < record["median_ms"] <= record["p95_ms"] <= record["max_ms"]
            assert (record["over_2_ms"] == 0) == (record["max_ms"] <= 2)
            print("finger CPU work", record)
        rows = result["wrist"]
        for a, b in zip(
            rows, report["policy"]["return"] + report["policy"]["demo"], strict=True
        ):
            assert all(a[k] == b[k] for k in ("stage", "ms", "used_ms"))
            for field in ("cpu_ms", "native_ms"):
                assert len(a[field]) == REPEATS and min(a[field]) > 0
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a["stage"] == b["stage"] and a["used_ms"] == b["used_ms"]
            # Assume one visual worker. The second frame can be processed
            # once it is exposed and processing of the first frame is done.
            for first, last, early, final in zip(
                a["native_ms"], b["native_ms"], a["cpu_ms"], b["cpu_ms"], strict=True
            ):
                shifts.append(
                    (
                        first + last - (b["used_ms"] - b["ms"]),
                        max(a["ms"] + first, b["ms"]) + last - b["used_ms"],
                        max(a["ms"] + early, b["ms"]) + final - b["used_ms"],
                    )
                )
    late = np.array(shifts) > 0
    print(
        "budget exceeded (both after second / per exposure / per exposure planar)",
        late.sum(0).tolist(),
        "/",
        len(shifts),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=OUT / "exchange/demo")
    p.add_argument("--reference", type=Path, default=Path("reports/skills"))
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    path = a.out or ((a.reference if a.check else OUT) / "timing.json")
    if a.check:
        data = json.loads(path.read_text())
    else:
        data = {
            key: measure(logged(a.reference, key), a.source / (stem + ".npz"))
            for key, stem in TRIALS.items()
        }
    check(a.reference, data)
    if not a.check:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
