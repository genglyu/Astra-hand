"""Causal CPU example. No simulator, graphics library, or training runtime."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from pen_policy import ENC_TIMES, FRAME_TIMES, GATES, Attempt


def replay(net, rgb, encoders, prior=None, *, extracted=False, times=None):
    """Run one take. Stream observations only once they can have arrived."""
    policy = Attempt(net, prior)
    i = j = 0
    for tick in GATES:
        while i < len(FRAME_TIMES) and (
            FRAME_TIMES[i] == 0 or FRAME_TIMES[i] + 20 <= tick
        ):
            t = int(FRAME_TIMES[i])
            if extracted:
                policy.rgb_points[t] = rgb[i]
            else:
                start = time.perf_counter_ns()
                policy.image(t, rgb[i])
                if times is not None:
                    times["frame"].append((time.perf_counter_ns() - start) * 1e-6)
            i += 1
        while j < len(ENC_TIMES) and ENC_TIMES[j] <= tick:
            policy.joint(ENC_TIMES[j], encoders[j])
            j += 1
        start = time.perf_counter_ns()
        policy.step(tick)
        if times is not None:
            times["block"].append((time.perf_counter_ns() - start) * 1e-6)
    assert i == len(rgb) == len(FRAME_TIMES)
    assert j == len(encoders) == len(ENC_TIMES)
    return np.vstack(policy.commands), policy.next_memory, policy


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def check(folder, repeats=3, capture=None):
    with np.load(folder / "weights.npz", allow_pickle=False) as f:
        net = dict(f)
    with np.load(folder / "observations.npz", allow_pickle=False) as f:
        rgb, encoders, reset = f["rgb"], f["encoders"], f["reset"]
        assert set(f.files) == {"rgb", "encoders", "reset"}
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        expected = f["commands"]
    assert len(expected) == len(rgb) == len(encoders) == len(reset) and reset[0]
    times = {"frame": [], "block": []}
    for k in range(repeats + 1):
        previous = None
        traces = []
        for i, (images, q, start) in enumerate(zip(rgb, encoders, reset, strict=True)):
            if start:
                previous = None
            actions, previous, _ = replay(
                net, images, q, previous, times=times if k else None
            )
            target = expected[i]
            err = float(abs(actions - target).max())
            ok = digest(actions) == digest(target)
            traces.append(
                {
                    "trial": i + 1,
                    "balance_mm": round(previous, 5),
                    "exact": ok,
                    "error_rad": err,
                }
            )
            if not ok and (not np.isfinite(err) or err > 1e-7):
                raise ValueError(f"Unexpected commands in trial {i + 1}")
        if k == 0 and capture:
            np.save(capture, actions)
    stats = {
        name + "_ms": dict(
            zip(
                ("p50", "p95", "p99", "max"),
                np.percentile(samples, [50, 95, 99, 100]).round(5).tolist(),
                strict=True,
            )
        )
        for name, samples in times.items()
    }
    return {
        "trials": traces,
        "timings": stats,
        "repeats": repeats,
        "steps_per_trial": len(actions),
        "no_dynamics_or_torch": not any(
            m in sys.modules for m in ("mujoco", "torch", "scipy")
        ),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--capture", type=Path, help="Save the final commands to a NumPy file"
    )
    opt = ap.parse_args()
    if opt.repeats < 1:
        ap.error("--repeats must be positive")
    print(json.dumps(check(opt.folder, opt.repeats, opt.capture), indent=2))
