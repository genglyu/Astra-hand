"""Causal 20 ms samples, with separate next-window labels for offline learning.

A training scene can be shared with other training rollouts but never with the
validation split. The full-robot, rendered tests start from different seeds.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from hand import ROOT, axis
from pass_lab import held_out
from pen_lab import WORK
from pen_policy import END
from spin import FWD

STEP = 20
CLOCK = np.arange(0, END, STEP)
CAMERA = CLOCK[::2] - 20
TOUCH = np.arange(13, 22)
FIRST = 240
ARC = 480


def compress(q, u, px, d, repeat, p, a, support, depth, *, passed=None):
    # q includes t=0, u always precedes the sample by 4 ms (ignored at t=0).
    # Labels include the END of the horizon at t+20.
    n = len(q)

    def windows(v):
        return v.reshape(n, -1, STEP)

    radius = np.hypot(a @ FWD, a[..., 1])
    w = np.unwrap(np.arctan2(-a[..., 1], a @ FWD), axis=1)
    w = (w - w[:, :1]) / (2.0 * np.pi)
    active = support > 0.005
    near = np.linalg.norm(p - np.array([3.0, -24.0, 140.0]), axis=-1) < 104.0
    success = np.ones((n, len(CLOCK)), bool)
    success &= windows(radius[:, 1:]).min(2) > 0.08
    success[:, 0] &= radius[:, 0] > 0.08
    for k in range(5):
        i = FIRST + k * ARC
        j = i + ARC
        score = (
            (abs(w[:, j] - w[:, i] - 1) < 0.125)
            & (abs(w[:, j] - k - 1) < 0.125)
            & (radius[:, i : j + 1].mean(1) > 0.29)
            & (active[:, i:j].mean(1) > 0.9)
        )
        success[:, j // STEP - 1] &= score
    # Wobble and support are evaluated on the entire final 500 ms only.
    done = (
        (abs(w[:, -1] - 5.0) < 0.06)
        & (np.ptp(w[:, -501:], axis=1) * 360.0 < 7.0)
        & (active[:, -500:].mean(1) > 0.95)
    )
    success[:, -1] &= done
    success = np.logical_and.accumulate(success, axis=1)
    if passed is not None:
        success[:, -1] = passed
    end = CLOCK + STEP
    return {
        "q": q[..., TOUCH].astype("f"),
        "u": u[..., TOUCH].astype("f"),
        "px": px.reshape(n, -1, 4).astype("f"),
        "d": d.astype("f"),
        "repeat": np.asarray(repeat, bool),
        "pose": np.concatenate([p[:, end], a[:, end]], axis=2).astype("f"),
        "initial": np.concatenate([p[:, 0], a[:, 0]], axis=1).astype("f"),
        "turns": w[:, end].astype("f"),
        "low": windows(radius[:, 1:]).min(2).astype("f"),
        "support": windows(active).mean(2).astype("f"),
        "near": near[:, end],
        "success": success,
        "depth": windows(depth).max(2).astype("f"),
    }


def simulated(arr, after, trace, labels):
    commands, photos, joints = trace[-1]
    q = np.stack([joints[i] for i in CLOCK], axis=1)
    u = np.concatenate(commands, axis=1)[:, np.maximum(0, CLOCK - 4) // 2]
    u[:, 0] = q[:, 0]
    px = np.stack([photos[i] for i in CAMERA], axis=1)
    # A projected end outside the image, or a very short one-sided
    # projection, is not a new observation.
    valid = ((px > [2, 2]) & (px < [478, 358])).all((-1, -2))
    valid &= np.linalg.norm(px[:, :, 1] - px[:, :, 0], axis=-1) > 54.0
    px[~valid] = np.nan
    d = np.stack([arr["d"], after["d"]], axis=1)
    s = np.concatenate(
        [arr["x"][:, None, 23:30]] + [a[:, :, 23:30] for a, b in trace[:-1]], axis=1
    )
    r = np.concatenate([b[:, :, :2] for a, b in trace[:-1]], axis=1)
    result = compress(
        q,
        u,
        px,
        d,
        arr["repeat"],
        s[..., :3] * 1000.0,
        axis(s[..., 3:]),
        r[:, :, 1],
        -r[:, :, 0] * 1000.0,
        passed=labels["live"][:, -1],
    )
    return dict(result, scene=arr["scene"], validation=held_out(arr), source=arr["id"])


def measured(files):
    """Load full T800 traces after the run. Never add labels to feature inputs."""
    ticks = (CLOCK + 160) // 4

    def one(file):
        with np.load(file, allow_pickle=False) as z:
            q = z["q"][ticks]
            u = z["u"][ticks - 1]
            u[0] = q[0]
            pose = z["truth_pose"]
            return {
                "q": q,
                "u": u,
                "px": z["px"][(CAMERA + 140) // 40],
                "d": z["estimates"],
                "repeat": z["probe_ms"] == 0,
                "p": pose[:, :3],
                "a": pose[:, 3:6],
                "support": z["truth_support"],
                "depth": z["truth_depth"][:, 1],
                "passed": z["truth_pass"],
            }

    rec = [one(f) for f in files]
    arrays = {k: np.stack([x[k] for x in rec]) for k in rec[0]}
    return compress(**arrays)


def main(o):
    from pulse_bank import concatenate, select
    from pulse_lab import Fixture, batch, domain, retry, start

    nets = [dict(np.load(name)) for name in o.net]
    data = dict(np.load(o.data))
    rng = np.random.default_rng(o.seed)
    lab = Fixture(o.jobs)
    outputs = []
    start_time = monotonic()
    try:
        for k in range(o.batches):
            # Holdout uses a disjoint set of opposite-ballast pairs.
            idx = rng.choice(len(data["x"]), o.size, replace=True)
            net = nets[k % len(nets)]
            regime = ("random", "stress", "bank", "random", "plain")[
                (k // len(nets)) % 5
            ]
            a = start(domain(select(data, idx), rng, regime), net)
            for j in range(o.repeat):
                if j:
                    a = retry(a)
                nxt, labels, trace = batch(lab, net, a, rng, again=j > 0, trace=True)
                rows = simulated(a, nxt, trace, labels)
                outputs.append(rows)
                print(
                    k,
                    j,
                    regime,
                    round(monotonic() - start_time, 1),
                    round(rows["success"][:, -1].mean(), 3),
                    round(np.isfinite(rows["px"]).mean(), 3),
                    flush=True,
                )
                a = nxt
                del trace
    finally:
        lab.close()
    pool = concatenate(outputs)
    assert not (
        set(pool["scene"][pool["validation"]]) & set(pool["scene"][~pool["validation"]])
    )
    o.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(o.out, **pool)
    print("trials", len(pool["scene"]), int(pool["validation"].sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--net", type=Path, nargs="+", default=[ROOT / "models/desk_spin.npz"]
    )
    p.add_argument(
        "--data", type=Path, default=ROOT / "models/training/desk_starts_v2.npz"
    )
    p.add_argument("--out", type=Path, default=WORK / "turn_bank.npz")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--seed", type=int, default=14694421)
    p.add_argument("--size", type=int, default=80)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--repeat", type=int, default=2)
    main(p.parse_args())
