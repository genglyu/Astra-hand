"""Reproducible camera observer benchmark. Keep labels outside all inference functions."""

import argparse
import json
from time import monotonic

import numpy as np
from hand import ROOT
from optics import RIG
from scipy.spatial.transform import Rotation
from sight import (
    BLANKS,
    SETUPS,
    TICKS,
    FrameModel,
    exposures,
    extract,
    normalize_state,
    sensor_noise,
    unit,
)
from sight_data import CACHE, SEEDS
from weighted import OUTPUT

DEST = OUTPUT / "sight"
OBSERVER = ROOT / "models" / "observer.npz"
WINDOW = 40
CONTACT = 0.10
DYNAMIC_END = 1200


def labels(src):
    q = src["qpos"]
    v = src["velocity"]
    t = src["ticks"]
    r = Rotation.from_quat(q[t, 25:], scalar_first=True).as_matrix()
    x = r[:, :, 0]
    n = r[:, :, 2]
    # qvel of a free joint stores angular velocity in the body frame.
    prefix = np.r_[0, np.cumsum(v[:, 5])]
    a = np.maximum(0, t - WINDOW)
    spin = (prefix[t + 1] - prefix[a + 1]) / np.maximum(1, t - a)
    contact = src["force"][t] > CONTACT
    return np.column_stack((q[t, 22:25], n, contact, spin, x, v[t, :3])).astype(
        np.float64
    )


def dataset(split, noise=True, folder=CACHE):
    files = sorted((folder / split).glob("[0-9][0-9][0-9][0-9].npz"))
    if not files:
        raise FileNotFoundError("Run ./run.sh sight-data first")
    target = []
    markers = []
    masks = []
    for i, path in enumerate(files):
        with np.load(path) as src:
            target.append(labels(src))
            m = src["marks"]
            rng = np.random.default_rng([SEEDS[split] + 200003, i])
            markers.append(sensor_noise(m, rng) if noise else m)
            masks.append(src["masks"])
    return np.array(markers), np.array(masks), np.array(target)


def history(marks, masks, config, stamps):
    return extract(
        config, stamps, lambda c, t: (marks[:, t // 10, c], masks[:, t // 10, c])
    )


def angular(a, b):
    return np.degrees(
        np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))
    )


def stats(x):
    return np.round(np.percentile(x, [50, 95]), 5).tolist()


def detect(pred, truth):
    a = truth > 0.5
    b = pred >= 0.5
    correct = (a & b).sum()
    tn = (~a & ~b).sum()
    return {
        "rate": float(a.mean()),
        "accuracy": float((a == b).mean()),
        "balanced": float(0.5 * (correct / max(1, a.sum()) + tn / max(1, (~a).sum()))),
        "brier": float(np.square(pred - truth).mean()),
        "release_recall": float(tn / max(1, (~a).sum())),
        "contact_recall": float(correct / max(1, a.sum())),
        "release_precision": float(tn / max(1, (~b).sum())),
    }


def errors(y, p):
    err = np.linalg.norm(p[..., :3] - y[..., :3], axis=-1) * 1e3
    ang = angular(y[..., 3:6], p[..., 3:6])
    roll = angular(y[..., 9:12], p[..., 9:12])
    return {
        "mm": stats(err),
        "axis_deg": stats(ang),
        "stripe_deg": stats(roll),
        "spin_mae_rad_s": float(np.mean(abs(y[..., 8] - p[..., 8]))),
        "interaction": detect(p[..., 6:8], y[..., 6:8]),
    }


def measured_spin(p, separation_ms):
    """Parallel transport the old stripe direction by the shortest change of pen axis."""
    lag = separation_ms // 10
    n0, n1 = p[:, :-lag, 3:6], p[:, lag:, 3:6]
    x0, x1 = p[:, :-lag, 9:12], p[:, lag:, 9:12]
    v = np.cross(n0, n1)
    cross = np.cross(v, x0)
    x = (
        x0
        + cross
        + np.cross(v, cross) / np.maximum(1e-6, 1 + (n0 * n1).sum(-1, keepdims=True))
    )
    angle = np.arctan2((n1 * np.cross(x, x1)).sum(-1), (x * x1).sum(-1))
    return angle * (1000 / separation_ms)


def rotation_readout(held, truth, age):
    # The reference rate is physical spin averaged over the PRECEDING 40 ms,
    # at the time of the latest available image. Do not compare it with future speed.
    spin = measured_spin(held, WINDOW)
    t = TICKS - age
    valid = (t[4:] - t[:-4] == WINDOW) & (TICKS[4:] < DYNAMIC_END)
    measured = spin[:, valid]
    ref = truth[:, t[4:][valid] // 10, 8]
    moving = np.abs(ref) > 3
    return {
        "error_rad_s": stats(abs(measured - ref)),
        "mae_rad_s": float(abs(measured - ref).mean()),
        "moving_count": int(moving.sum()),
        "sign_agreement_above_3": float(((ref * measured)[moving] > 0).mean()),
    }


def evaluate(truth, pred, age):
    report = errors(truth, pred)
    fast = TICKS < DYNAMIC_END
    report["active"] = errors(truth[:, fast], pred[:, fast])
    report["age_ms"] = stats(age)
    # An observation normally aged <=30 ms becomes stale while all cameras are blanked.
    gap = np.logical_or.reduce(
        [(TICKS >= l + 40) & (TICKS < r + 20) for l, r in BLANKS]
    )
    report["blank_region"] = errors(truth[:, gap], pred[:, gap])
    report["blank_region"]["age_ms"] = stats(age[gap])
    return report


def triangulate(marks, truth, views):
    pos = []
    inward = []
    centers = []
    for c in views:
        m = marks[:, TICKS // 10, c, :2]
        pos.append(m[..., 2] > 0)
        u = RIG[c].unit(m[..., :2])
        inward.append(np.eye(3) - u[..., None, :] * u[..., :, None])
        centers.append(np.array(RIG[c].pos))
    seen = np.stack(pos).all(0).all(-1)
    z = sum(a @ b for a, b in zip(inward, centers))
    pts = np.linalg.solve(sum(inward)[seen], z[seen, ..., None])[..., 0]
    est = pts.mean(-2)
    axis = unit(pts[:, 1] - pts[:, 0])
    return {
        "complete": float(seen.mean()),
        "n": int(seen.sum()),
        "mm": stats(np.linalg.norm(est - truth[seen, :3], axis=-1) * 1e3),
        "axis_deg": stats(angular(axis, truth[seen, 3:6])),
    }


def infer(train, samples, name, alpha=25.0, save=None):
    x, h, y = train
    m, s, truth = samples
    config = SETUPS[name]
    held = []
    future = []
    age = []
    for t in TICKS:
        stamps = exposures(config, t)
        k = max(z[0] for z in stamps.values())
        age.append(t - k)
        source = history(x, h, config, stamps)
        features = history(m, s, config, stamps)
        model = FrameModel.fit(source, y[:, t // 10], alpha)
        future.append(model(*features))
        if save is not None:
            model.export(save, t)
        last = FrameModel.fit(source, y[:, k // 10], alpha)
        held.append(last(*features))
    age = np.array(age)
    held = np.stack(held, 1)
    future = np.stack(future, 1)
    y = truth[:, TICKS // 10]
    extrapolated = held.copy()
    extrapolated[..., :3] += held[..., 12:] * age[None, :, None] * 0.001
    report = {
        "now": evaluate(y, future, age),
        "hold": evaluate(y, held, age),
        "constant_speed_mm": stats(
            np.linalg.norm(y[..., :3] - extrapolated[..., :3], axis=-1) * 1000
        ),
    }
    if config.stripes:
        report["stripe_rate_at_last_exposure"] = rotation_readout(held, truth, age)
    return report, (future, held, age)


def bench(opt):
    t = monotonic()
    dest = opt.out
    dest.mkdir(parents=True, exist_ok=True)
    train = dataset("fit")
    sample_dir = CACHE if not opt.challenge else CACHE / opt.challenge
    data = dataset(opt.split, folder=sample_dir)
    if opt.split == "test" and not opt.challenge:
        (dest / "sample.npz").write_bytes(
            (sample_dir / "test" / "0000.npz").read_bytes()
        )
    print("Loaded", len(train[0]), len(data[0]), round(monotonic() - t, 1), flush=True)
    y = data[2][:, TICKS // 10]
    mean = normalize_state(train[2][:, TICKS // 10].mean(0))
    prior = np.broadcast_to(mean, y.shape)
    report = {
        "episodes": len(y),
        "fit": len(train[0]),
        "split": opt.split,
        "seed": SEEDS[opt.split],
        "alpha": opt.alpha,
        "window_ms": WINDOW,
        "normal_label_n": CONTACT,
        "noise": {
            "centroid_sd_px": 0.6,
            "head_depth_sd_mm": 1.5,
            "detection_miss": 0.02,
        },
        "t_ms": [int(TICKS[0]), int(TICKS[-1]), 10],
        "dynamic_end_ms_exclusive": DYNAMIC_END,
        "blank_ms": BLANKS,
        "p50_p95": True,
        "clock": evaluate(y, prior, np.zeros(len(TICKS))),
        "visibility": {},
        "stereo": {},
        "setups": {},
    }
    clean = dataset(opt.split, noise=False, folder=sample_dir)[0][:, TICKS // 10]
    report["challenge"] = opt.challenge
    for c, lens in enumerate(RIG):
        vis = clean[:, :, c, :2, 2] > 0
        report["visibility"][lens.name] = {
            "one_or_more": float(vis.any(-1).mean()),
            "both": float(vis.all(-1).mean()),
        }
    for name, pair in (("wrists", (0, 1)), ("outer", (2, 3))):
        ok = (np.take(clean, pair, axis=2)[..., :2, 2] > 0).all((-2, -1))
        report["stereo"][name] = triangulate(data[0], y, pair)
        report["stereo"][name]["complete_clean"] = float(ok.mean())
    print(
        "prior",
        report["clock"]["mm"],
        report["clock"]["axis_deg"],
        report["clock"]["active"]["interaction"]["balanced"],
        "stereo",
        report["stereo"],
        flush=True,
    )
    log = {"t": TICKS, "clock": prior[0], "truth": y}
    if opt.challenge == "push":
        onset = []
        for i in range(len(y)):
            with np.load(sample_dir / opt.split / f"{i:04d}.npz") as d:
                onset.append(int(d["impulse_ms"]))
        log["impulse_ms"] = np.array(onset)
        relative = TICKS[None, :] - np.array(onset)[:, None]
    for name in opt.modes:
        blob = {"setup": name, "times": TICKS} if name == opt.export else None
        val, (pred, held, age) = infer(train, data, name, opt.alpha, blob)
        if opt.challenge == "push":
            val["after_impulse"] = {}
            for low, high in ((0, 30), (30, 80), (80, 160), (160, 300)):
                selected = (relative > low) & (relative <= high)
                val["after_impulse"][f"{low}_{high}"] = errors(
                    y[selected], pred[selected]
                )
        report["setups"][name] = val
        log[name] = pred.astype(np.float32)
        log[name + "_held"] = held.astype(np.float32)
        log[name + "_age"] = age
        if blob is not None:
            np.savez_compressed(OBSERVER, **blob)
        r = val["now"]
        print(
            name,
            "estimated",
            r["mm"],
            "axis",
            r["axis_deg"],
            "roll",
            r["stripe_deg"],
            "omega",
            round(r["active"]["spin_mae_rad_s"], 3),
            "balanced",
            round(r["active"]["interaction"]["balanced"], 3),
            "last",
            val["hold"]["mm"],
            "s",
            round(monotonic() - t, 2),
            flush=True,
        )
    key = opt.split + ("_" + opt.challenge if opt.challenge else "")
    (dest / (key + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(dest / (key + ".npz"), **log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--modes", choices=tuple(SETUPS), nargs="+", default=list(SETUPS))
    ap.add_argument("--alpha", type=float, default=25.0)
    ap.add_argument("--challenge", choices=("push", "shift", "blur"))
    ap.add_argument("--export", choices=tuple(SETUPS))
    ap.add_argument("--out", type=type(DEST), default=DEST)
    bench(ap.parse_args())
