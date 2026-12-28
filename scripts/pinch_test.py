"""Matched fresh test of the learned grip response on the reduced training rig."""

import argparse
from pathlib import Path

import numpy as np
from hand_reflex import encode, predict
from pen_protocol import checksum, dump
from pick_learn import DATA, HIST
from pick_world import OUT as RESULTS
from pinch_train import FORCE, GATES, OUT, Jig, load, policy, sense, step

MODES = ("constant", "strong", "average", "feedback", "switches")
MOMENTS = np.array([410, 435, 480, 505, 525, 550, 620, 760])


def calibrate(net, grips):
    with np.load(DATA) as f:
        n = int(0.86 * len(f["config"]))
        ang = f["config"][:n, 0]
        x = f["observed"][:n]
        times = f["t"]
    for a, g in grips.items():
        prior = np.zeros(7)
        for i, t in enumerate(GATES):
            h = np.median(x[ang == a, np.argmin(abs(times - t))], axis=0)
            obs = sense(net, i, a, g.close, h, np.full(3, -1.0), prior)
            net[f"average_{int(i)}_{int(a)}"] = obs
            prior = policy(net, i, obs)


def evaluate(net, lab, grips, seed, n, mode):
    rng = np.random.default_rng(seed)
    scores = []
    for start in range(0, n, 96):
        touch = mode == "switches"
        c, st, r, _u, info, _m = step(
            net,
            None,
            lab,
            grips,
            rng,
            min(n - start, 96),
            0.0,
            baseline=mode in ("constant", "strong"),
            miss=0.10,
            stress=0.38,
            log=True,
            touch=touch,
            force=1.07 if mode == "strong" else FORCE,
            freeze_signals=mode == "average",
        )
        angles = c[:, 0]
        q = st[:, MOMENTS[:, None] - 1 - HIST, 2:15]
        h = (
            q
            + rng.normal(0.0, 0.00035, (len(q), 1, 1, 13))
            + rng.normal(0.0, 0.0004, q.shape)
        )
        bits = (r[:, MOMENTS - 1, -3:] > 0.095).astype(float)
        if not touch:
            bits.fill(-1.0)
        shape = bits.shape[:2]
        poses = np.stack([grips[a].close for a in angles])
        x = encode(
            np.broadcast_to(MOMENTS, shape),
            np.broadcast_to(angles[:, None], shape),
            np.full(shape, FORCE),
            poses[:, None],
            h,
            bits,
        )
        pred = predict(net, x)[:, :, 0]
        scores.append(np.c_[c, info, pred])
    return np.vstack(scores)


def describe(arr):
    truth = arr[:, 10] > 0.5
    possible = abs(arr[:, 5]) <= 5
    normal = (
        possible
        & (abs(arr[:, 4]) <= 0.38)
        & (abs(arr[:, 5]) <= 2.4)
        & (abs(arr[:, 6]) <= 25.0)
        & (abs(arr[:, 7]) <= 1.7)
    )
    measures = {}
    for k, t in enumerate(MOMENTS):
        decision = arr[:, 20 + k] > 0.7
        measures[int(t)] = {
            "accepted": int(decision.sum()),
            "wrong": int((decision & ~truth).sum()),
            "miss": int((~decision & truth).sum()),
        }
    return {
        "n": len(arr),
        "secure": int(truth.sum()),
        "normal": int(normal.sum()),
        "normal_held": int(truth[normal].sum()),
        "within_5mm": int(possible.sum()),
        "within_5mm_held": int(truth[possible].sum()),
        "no_target": int((~possible).sum()),
        "unexpected_holds": int(truth[~possible].sum()),
        "force_sq": float(arr[:, 17].mean()),
        "command_speed_sq": float(arr[:, 18].mean()),
        "depth_over": int((arr[:, 16] >= 1.3).sum()),
        "gate": measures,
    }


def main(o):
    o.folder.mkdir(parents=True, exist_ok=True)
    net = dict(np.load(o.weights))
    lab = Jig(o.jobs)
    grips = load()
    calibrate(net, grips)
    rows = {}
    metrics = {}
    try:
        for mode in MODES:
            data = rows[mode] = evaluate(net, lab, grips, o.seed, o.n, mode)
            np.testing.assert_array_equal(rows["constant"][:, :10], data[:, :10])
            view = metrics[mode] = describe(data)
            print(
                mode, view["secure"], view["normal_held"], view["gate"][505], flush=True
            )
    finally:
        lab.close()
    np.savez_compressed(o.folder / "samples.npz", **rows)
    dump(
        o.folder / "metrics.json",
        {
            "seed": o.seed,
            "weight": checksum(o.weights),
            "shapes": checksum(Path("models/table_grips.npz")),
            "metrics": metrics,
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=946985)
    ap.add_argument("--weights", type=Path, default=OUT)
    ap.add_argument("--folder", type=Path, default=RESULTS / "reflex")
    ap.add_argument("--jobs", type=int, default=9)
    main(ap.parse_args())
