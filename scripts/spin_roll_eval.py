"""Validate apparent phase and registered velocity on recorded and independently rendered RGB."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json

import numpy as np
from optics import RIG, Renderer
from scipy.spatial.transform import Rotation
from spin import DIR
from spin_camera import RAILS, VIEW, W
from spin_occlusion import mask
from spin_roll import phase, stripe_colors, velocity, wrap


def truth(q):
    local = (
        Rotation.from_quat(q[:, 25:29], scalar_first=True)
        .inv()
        .apply(np.array(RIG[VIEW].pos) - q[:, 22:25])
    )
    return np.arctan2(local[:, 1], local[:, 0])


def errors(diff):
    z = diff[np.isfinite(diff)]
    valid = len(z)
    if not valid:
        return {"valid": 0, "n": len(diff)}
    return {
        "valid": valid,
        "n": len(diff),
        "median_abs": float(np.median(abs(z))),
        "p95_abs": float(np.percentile(abs(z), 95)),
        "peak_abs": float(np.max(abs(z))),
        "rmse": float(np.sqrt(np.mean(z * z))),
    }


def clip(name):
    with np.load(DIR / (name + ".npz")) as z:
        rgb = z["frames"]
        ticks = z["exposure_ms"].ravel()
        q = z["qpos"][ticks]
        ve = z["qvel"][:, -1]
    angles = truth(q)
    estimated = [phase(im) for im in rgb]
    pred = np.array([f[0] if f is not None else np.nan for f in estimated])
    i = np.where(np.diff(ticks) == 40)[0]
    raw = -wrap(pred[i + 1] - pred[i]) / 0.04
    corrected = np.array(
        [velocity(estimated[j], estimated[j + 1], 40) for j in i], float
    )
    target = np.array([ve[ticks[j] : ticks[j + 1]].mean() for j in i])
    report = {
        "phase_deg": errors(np.degrees(wrap(pred - angles))),
        "omega_without_compensation": errors(raw - target),
        "omega_rad_s": errors(corrected - target),
        "reference_rad_s": [float(target.min()), float(target.max())],
    }
    return (
        report,
        np.column_stack([ticks, pred, angles]),
        np.column_stack([ticks[i + 1], corrected, raw, target]),
    )


def variants(im, q, seed):
    # Use ground truth only to place artificial covers. Segmentation sees just the altered image.
    ix, j = stripe_colors(im)
    y, x = np.divmod(ix, W)
    uv = RIG[VIEW].project(q[22:25])
    rot = Rotation.from_quat(q[25:29], scalar_first=True)
    e = RIG[VIEW].project(q[22:25] + rot.apply([0.0, 0.0, 0.04])) - uv
    e /= np.linalg.norm(e)
    along = (np.column_stack([x, y]) + 0.5 - uv) @ e
    positive = along > 0
    rng = np.random.default_rng(seed)
    sign = rng.integers(2)

    def cover(what):
        v = im.copy()
        v[y[what], x[what]] = 96
        return v

    flip = im.copy()
    flip[y[positive], x[positive]] = (255.0 * RAILS[(j[positive] + 2) % 4]).astype(
        np.uint8
    )
    sliver = positive & (along < np.quantile(along, 0.75)) if len(x) else positive
    return {
        "clear": im,
        "ring_edge": mask(im, "edge", seed),
        "remove_window": cover(sliver),
        "partial_stripe": cover((x * np.cos(seed) + y * np.sin(seed)) % 18 < 6),
        "stripe_one_side": cover(positive == sign),
        "no_stripes": cover(np.ones(len(x), bool)),
        "conflict": flip,
        "no_image": mask(im, "missing", seed),
    }


def stress(n, seed):
    with np.load(DIR / "occlusion.npz") as z:
        q = z["q"]
    ids = np.random.default_rng(seed).choice(len(q), n, replace=False)
    qs = q[ids]
    true = truth(qs)
    rig = Renderer()
    table = []
    try:
        for i, pose in enumerate(qs):
            rgb = rig.image(pose, VIEW, dense=True)[0]
            sub = variants(rgb, pose, seed + i)
            row = []
            for image in sub.values():
                p = phase(image)
                row.append(p[0] if p is not None else np.nan)
            table.append(row)
    finally:
        rig.close()
    labels = list(sub)
    delta = np.degrees(wrap(np.array(table) - true[:, None]))
    report = {}
    for k, name in enumerate(labels):
        r = errors(delta[:, k])
        r["over_5deg"] = int((abs(delta[:, k]) > 5.0).sum())
        report[name] = r
    return report, {"ids": ids, "types": labels, "error_deg": delta, "truth_rad": true}


def main(n, seed):
    analysis = {"seed": seed}
    data = {}
    for key in ["lower", "upper"]:
        analysis[key], data[key + "_phase"], data[key + "_omega"] = clip(key)
    analysis["stress"], extra = stress(n, seed)
    np.savez_compressed(DIR / "roll.npz", **data, **extra)
    (DIR / "roll.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1250)
    p.add_argument("--seed", type=int, default=718011)
    a = p.parse_args()
    main(a.n, a.seed)
