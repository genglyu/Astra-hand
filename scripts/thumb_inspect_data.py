"""Collect paired probe and launch choices. All branches share the same sensor noise."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_probe import command
from thumb_probe_trials import Sense
from thumb_timing_data import MODES, SCALE, visual
from thumb_trials import trial

TRAIN = 288
TEST = 160
PROBES = (0, 12, -12)
SHIFTS = (0, -1800, 1800)


@lru_cache
def action(p, a):
    u = command(5, False).copy()
    u[20:80, 4] += np.rint(PROBES[p] * 1e6 * np.sin(np.arange(60) * np.pi / 30)).astype(
        np.int32
    )
    u[110:143, 6] += SHIFTS[a] * 1000
    u[143, 6] += max(0, SHIFTS[a]) * 1000
    return u / SCALE


@lru_cache
def reference(p):
    return (
        trial(("refined", "still", 0, 1, -1), True, targets=action(p, 0))[1]["q"][
            :110, :22
        ]
        * 1e6
    )


def collect(i):
    seed = 5100000 + i
    mode = MODES[i % 4]
    cases = []
    for p in range(3):
        scores = []
        for a in range(3):
            sensor = Sense(seed, mode, reference(p), stress="start")
            r, tr = trial(
                ("refined", "mix", seed, 1, -1),
                True,
                targets=action(p, a),
                servo=sensor,
            )
            scores.append([r[k] for k in ("passed", "safe", "turn", "solo", "stable")])
            e = sensor.estimate
            if not a:
                q = tr["q"][:111].copy()
                pre = np.r_[e.force[:20], e.delta[:20, :13].mean(0)]
                post = np.r_[e.pre(), e.force[20:110].reshape(9, 10).mean(1)]
            else:
                np.testing.assert_array_equal(q, tr["q"][:111])
                np.testing.assert_array_equal(post[:43], e.pre())
        if p:
            np.testing.assert_array_equal(cases[0][0], pre)
            np.testing.assert_array_equal(cases[0][2][0], q[19])
        cases.append((pre, post, q[[19, 90]], q[109, 22:25], scores))
    return [np.stack(x) for x in zip(*cases)]


def photo(job):
    i, q = job
    return np.array(
        [visual(state, 6200000 + 10 * i + j) for j, state in enumerate(q)], float
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        rows = []
        for i, row in enumerate(pool.map(collect, range(TRAIN + TEST))):
            rows.append(row)
            if (i + 1) % 32 == 0:
                print(i + 1, flush=True)
    arrays = dict(
        zip(("pre", "post", "q", "truth", "scores"), map(np.stack, zip(*rows)))
    )
    np.savez_compressed(out / "local.npz", **arrays)
    q = arrays["q"]
    with ProcessPoolExecutor(3) as pool:
        shots = list(
            pool.map(
                photo, enumerate(np.concatenate([q[:, :1, 0], q[:, :, 1]], axis=1))
            )
        )
    np.save(out / "vision.npy", shots)
