"""Time complete readout on the recorded pixels; never load physical labels."""

import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from monitor import Monitor, load
from observer import STEP, TIME

ROOT = Path(__file__).resolve().parents[2]
DESK = ROOT / "outputs/v5/desk"
REPORT = ROOT / "reports/vision"
CLOCK = TIME * STEP


def percentiles(duration):
    p = np.percentile(np.array(duration) * 1e-6, [50, 90, 99, 100])
    return {
        "samples": len(duration),
        "ms_p50_p90_p99_max": p.round(5).tolist(),
        "over_20ms": int(np.sum(np.array(duration) > 20000000)),
    }


def main():
    assets = load(dual=True)
    latency = {"rgb_tick": [], "encoder_tick": [], "finish": []}
    rows = [
        json.loads(line) for line in (DESK / "results.jsonl").read_text().splitlines()
    ]
    seen = set()
    rounds = direct = eligible = 0
    for r in rows:
        case = r["case"]
        if case["pair"] != 0:
            continue
        seen.add((case["group"], case["sign"]))
        file = DESK / f"{case['group']}_0_{case['sign']:+d}.npz"
        with np.load(file) as z:
            stamps, images = z["close_t"], z["close_rgb"]
        for j, spin in enumerate(e for e in r["events"] if e["state"] == "spin"):
            with np.load(DESK / f"samples/{r['id']:05d}_{j}.npz") as z:
                ticks = (CLOCK + 160) // 4
                q, u = z["q"][ticks], z["u"][ticks - 1]
                d = z["estimates"]
                repeat = int(z["probe_ms"]) == 0
                logged = z["px"][3:87]
            times = stamps - (spin["t"] + spin["probe_ms"])
            index = np.searchsorted(times, CLOCK[::2] - 20)
            np.testing.assert_array_equal(times[index], CLOCK[::2] - 20)
            policy = Monitor(assets, repeat=repeat, order=spin["direction"])
            rounds += 1
            for i, t in enumerate(CLOCK.tolist()):
                kw = {} if i % 2 else {"rgb": images[index[i // 2]], "exposure": t - 20}
                estimate = d[int(t >= 720)]
                start = perf_counter_ns()
                packet = policy.update(t, q[i], u[i], **kw)
                policy.after_action(t, estimate)
                elapsed = perf_counter_ns() - start
                latency["encoder_tick" if i % 2 else "rgb_tick"].append(elapsed)
                if not i % 2:
                    if packet["observed"] is not None:
                        direct += 1
                        np.testing.assert_allclose(
                            packet["observed"], logged[i // 2], atol=1e-5
                        )
                    else:
                        assert not np.isfinite(logged[i // 2]).all()
            start = perf_counter_ns()
            yes = policy.finish()
            latency["finish"].append(perf_counter_ns() - start)
            eligible += int(yes["fusion"])
    result = {
        "processor": platform.machine(),
        "clock": "20 ms updates, exposures -20..3300 ms, 20 ms transport",
        "numpy": np.__version__,
        "placements": len(seen),
        "rounds": rounds,
        "accepted_frames": direct,
        "round_level_fusion_calls": eligible,
        "includes": "NumPy RGB fit, pose, direction, actor belief observer. Final summary timed separately.",
        "excludes": "Loading, rendering, motor policy and hardware transport.",
        **{k: percentiles(values) for k, values in latency.items()},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
