"""Offline-only sensor ablation. The motion policy never reads these contact signals."""

import argparse
import json
import multiprocessing as mp

import numpy as np
from spin import CACHE, DIR, PERIOD, SETTLE, cases, components
from spin_run import Engine, config


def setup(g):
    global sim
    with np.load(config(g)) as z:
        sim = Engine(dict(z), False)


def probe(pair):
    i, row = pair
    drive = "clock" if i % 2 else "fixed"
    r, d = sim.run(row, 8, drive, save_frames=True)
    end = SETTLE + r["valid_turns"] * PERIOD
    t = np.arange(SETTLE + 32, end + 1, 10)
    q = d["qpos"]
    phi = np.unwrap(components(q)[2])
    # Velocity in the pen's local free-joint coordinate system; the last axis is longitudinal.
    roll = d["qvel"][:, -1]
    sweep = np.diff(phi) * 1.0e3
    shift = (np.diff(d["com_m"], axis=0) * d["directed_axis"][:-1]).sum(1) * 1000
    phase = 2 * np.pi * (t - SETTLE) / PERIOD
    idx = t[:, None] - np.arange(30, 0, -1)
    pre = d["ctrl"][idx[:, [0, 15, 29]]]
    # Encoders quantized to 0.1 degrees. Only the digit groups recovered by motor optimization vary.
    joint = np.round(np.degrees(q[idx[:, [0, 15, 29]] + 1, :22]), 1)
    support = np.round(d["normal_n"][idx].reshape(len(t), 3, 10, 6).mean(2), 2)
    shear = np.round(d["shear_n"][idx].reshape(len(t), 3, 10, 18).mean(2), 2)
    labels = np.column_stack([roll, sweep, shift])[idx[:, -10:]].mean(1)
    return np.column_stack(
        [
            np.full(len(t), i),
            np.sin(phase),
            np.cos(phase),
            pre.reshape(len(t), 66),
            joint.reshape(len(t), 66),
            support.reshape(len(t), 18),
            shear.reshape(len(t), 54),
            labels,
        ]
    )


def collect(n, seed, g, jobs):
    with mp.get_context("spawn").Pool(jobs, initializer=setup, initargs=(g,)) as pool:
        rows = pool.map(probe, enumerate(cases(n, seed)))
    return np.vstack(rows)


def fit(data, seed):
    from sklearn.ensemble import ExtraTreesRegressor

    # Split on trial identity, not time bins. Both blind policies appear on both sides.
    records = {}
    i = data[:, 0].astype(int)
    keep = i % 5 < 3
    train = data[keep]
    test = data[~keep]
    for key, cols in [
        ("drive", 69),
        ("encoders", 135),
        ("normal", 153),
        ("shear", 207),
    ]:
        x = train[:, 1:cols]
        y = train[:, -3:]
        y_mean = y.mean(0)
        y_std = y.std(0)
        live = x.std(0) > 1.0e-6
        estimator = ExtraTreesRegressor(
            n_estimators=44,
            min_samples_leaf=4,
            max_features=0.35,
            max_depth=16,
            random_state=seed,
            n_jobs=7,
        )
        estimator.fit(x[:, live], (y - y_mean) / y_std)
        pred = estimator.predict(test[:, 1:cols][:, live]) * y_std + y_mean
        error = pred - test[:, -3:]
        window = np.abs(test[:, -3:]) > np.array([1.0, 1.0, 0.015])
        mismatch = (np.sign(pred) != np.sign(test[:, -3:])) & window
        records[key] = {
            "rmse": np.sqrt((error**2).mean(0)).tolist(),
            "mae": np.abs(error).mean(0).tolist(),
            "direction_error": (
                mismatch.sum(0) / np.maximum(1, window.sum(0))
            ).tolist(),
        }
        print(
            key,
            np.round(records[key]["rmse"], 3),
            np.round(records[key]["direction_error"], 4),
            flush=True,
        )
    return {
        "train_trials": len(np.unique(train[:, 0])),
        "test_trials": len(np.unique(test[:, 0])),
        "train_windows": len(train),
        "test_windows": len(test),
        "labels": ["axial_rad_s", "cone_rad_s", "slide_m_s"],
        "above_threshold": window.sum(0).tolist(),
        "results": records,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=682327)
    ap.add_argument("--read", action="store_true")
    opt = ap.parse_args()
    out = {}
    for g in [2, 0]:
        src = CACHE / f"shear{g}.npz"
        if not opt.read:
            x = collect(opt.n, opt.seed, g, opt.jobs)
            np.savez_compressed(src, data=x)
        else:
            x = np.load(src)["data"]
        print("group", g, x.shape, flush=True)
        out[str(g)] = fit(x, opt.seed)
    DIR.mkdir(exist_ok=True, parents=True)
    (DIR / "shear.json").write_text(json.dumps(out, indent=2) + "\n")
