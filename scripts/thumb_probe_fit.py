"""Train the launch tree, then collect paired catch outcomes under that frozen tree."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from thumb_attention_stats import read
from thumb_probe import CATCHES, PULSES, SLOTS, choose_pulse, command
from thumb_probe_data import split
from thumb_probe_trials import Sense, nominal
from thumb_timing_data import SCALE, targets, visual, write_csv
from thumb_timing_fit import pack
from thumb_trials import trial


def fit_launch(folder):
    rows = [read(folder / f"launch{i}.csv") for i in range(len(PULSES))]
    work = split("dev", 32) + split("val", 12)
    n = len(split("dev", 32))
    x = np.load(folder / "launch0.npz")["x"]
    for i, rr in enumerate(rows):
        assert [int(r["seed"]) for r in rr] == [s for _, s, _, _ in work]
        np.testing.assert_array_equal(x, np.load(folder / f"launch{i}.npz")["x"])
    y = np.array([[int(r["passed"]) for r in rr] for rr in rows]).T
    fixed = int(y[:n].sum(0).argmax())
    print("fixed", fixed, y[:n].sum(0), y[n:].sum(0))
    best = None
    for depth in (1, 2, 3, 4, 5):
        for size in (96, 48, 24, 12):
            tree = DecisionTreeRegressor(
                max_depth=depth, min_samples_leaf=size, random_state=155
            ).fit(x[:n], y[:n] - y[:n].mean(1, keepdims=True))
            a = tree.predict(x).argmax(1)
            hits = y[np.arange(len(a)), a]
            score = (hits[n:].sum(), -tree.get_n_leaves())
            if len(set(a)) > 1 and (best is None or score > best[0]):
                best = score, pack(tree), a, (depth, size)
    score, tree, a, conf = best
    print("choice", score, conf, np.bincount(a), tree[tree[:, 0] >= 0, :2], flush=True)
    assert all(choose_pulse(tree, row) == idx for row, idx in zip(x, a, strict=True))
    np.savez(
        folder / "tree.npz",
        launch=tree,
        fixed=fixed,
        ref=nominal(True),
        rest=nominal(False),
    )
    return list(zip(work, a, strict=True))


def collect(job):
    (g, s, b, mode), pulse, action = job
    sensor = Sense(s, mode, nominal(True))
    u = command(pulse).copy()
    u[370:] = targets(action)[370:]
    r, path = trial(("refined", g, s, b, -1), True, targets=u / SCALE, servo=sensor)
    q = path["q"][::b][list(SLOTS)]
    x = None
    if action == 112:
        rgb = np.array([visual(qt, s) for qt in q], float)
        x = (
            rgb,
            sensor.encoder[:371, :13],
            sensor.estimate.force,
            sensor.estimate.trim[:13],
        )
    return {**r, "mode": mode, "pulse": pulse, "action": action}, q, x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    work = fit_launch(args.folder)
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for act in reversed(CATCHES):
            result = list(pool.map(collect, [(case, a, act) for case, a in work]))
            rr, q, xx = zip(*result, strict=True)
            rows.extend(rr)
            if act == 112:
                states = np.array(q)
                rgb, enc, pad, trim = zip(*xx, strict=True)
                np.savez(
                    args.folder / "sensors.npz", rgb=rgb, enc=enc, pad=pad, trim=trim
                )
            else:
                np.testing.assert_array_equal(states, q)
            print("catch", act, sum(r["passed"] for r in rr), flush=True)
    write_csv(args.folder / "catches.csv", rows)
