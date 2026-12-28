"""Stress the actual color front end. Synthetic occluders are inserted before segmentation."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from time import monotonic

import numpy as np
from hand import ROOT, axis
from optics import RIG, Renderer
from scipy.spatial.transform import Rotation
from spin import CACHE, DIR, SETTLE, cases, cycle, initial, make, placement
from spin_camera import BANDS_MM, VIEW, W, colors, metric_pose, observe, read

MODES = (
    "clear",
    "edge",
    "slice",
    "end",
    "inner",
    "opposite",
    "one_side",
    "missing",
    "wrong_color",
    "reversed",
    "bar",
    "strip",
    "sliver",
    "distractor",
)
lens = RIG[VIEW]


def mask(rgb, mode, seed):
    if mode == "clear":
        return rgb
    if mode == "missing":
        return np.zeros_like(rgb)
    ix, labels = colors(rgb)
    rng = np.random.default_rng(seed)
    out = rgb.copy()
    y, x = np.divmod(ix, W)
    if mode == "wrong_color" or mode == "reversed":
        from spin_camera import TINTS

        sel = (
            np.array([5, 1, 2, 3, 4, 0])
            if mode == "wrong_color"
            else np.arange(5, -1, -1)
        )
        out[y, x] = (255 * TINTS[sel[labels]]).astype(np.uint8)
        return out
    erase = np.zeros(ix.size, dtype=bool)
    sign = rng.integers(2)
    if mode == "end":
        erase = labels == 5 * sign
    elif mode == "opposite":
        erase = (labels == 0) | (labels == 5)
    elif mode == "inner":
        erase = (labels == 2) | (labels == 3)
    elif mode == "one_side":
        erase = (labels >= 3) == bool(sign)
    elif mode == "distractor":
        # A second plausible patch, same hue far from the real one.
        from spin_camera import TINTS

        j = 5 * sign
        out[130:145, 40:55] = (255 * TINTS[j]).astype(np.uint8)
        return out
    elif mode in ("bar", "strip"):
        selected = labels == rng.integers(6)
        if not selected.any():
            return out
        if mode == "bar":
            angle = rng.uniform(-np.pi, np.pi)
            side = (x - x[selected].mean()) * np.cos(angle) + (
                y - y[selected].mean()
            ) * np.sin(angle)
            erase = np.abs(side - rng.uniform(-16, 16)) < rng.uniform(6.0, 31.0)
        else:
            # Intersect many rings on the same side of the shaft.
            pts = np.column_stack([x - x.mean(), y - y.mean()])
            _, vec = np.linalg.eigh(pts.T @ pts)
            w = pts @ vec[:, 0]
            erase = (w if sign else -w) < rng.uniform(-9.5, 1.0)
    elif mode in ("edge", "slice", "sliver"):
        j = 5 * sign if mode == "edge" else rng.integers(6)
        selected = labels == j
        if not np.any(selected):
            return out
        angle = rng.uniform(-np.pi, np.pi)
        side = (x - x[selected].mean()) * np.cos(angle) + (
            y - y[selected].mean()
        ) * np.sin(angle)
        fraction = (
            0.5
            if mode == "edge"
            else rng.uniform(0.92, 0.99)
            if mode == "sliver"
            else rng.uniform(0.08, 0.92)
        )
        gate = np.quantile(side[selected], fraction)
        erase = selected & (side <= gate)
    else:
        raise ValueError(mode)
    out[y[erase], x[erase]] = np.array([83, 83, 83], np.uint8)
    return out


def collect(n, seed, output, save_examples=False):
    import mujoco as mj
    from mujoco.rollout import rollout
    from PIL import Image

    tic = monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    rig = Renderer()
    m = make()
    rows = []
    rng = np.random.default_rng(seed)
    x = cases(n, seed)
    with np.load(ROOT / "controls/spin_bank.npz") as net:
        p = net["initial"][:, 0]
    try:
        for i, row in enumerate(x):
            g = i % 3
            drive = p[g]
            u = np.vstack(
                [np.tile(placement(g)[1], (SETTLE, 1)), np.tile(cycle(drive), (2, 1))]
            )
            state = rollout(m, mj.MjData(m), initial(g, row[None]), u)[0][
                0, SETTLE - 1 :: 40, 1:30
            ]
            for j, q in enumerate(state):
                q[25:] = (
                    Rotation.from_quat(q[25:], scalar_first=True)
                    * Rotation.from_euler("z", row[7])
                ).as_quat(scalar_first=True)
                rgb = rig.image(q, VIEW, dense=True)[0]
                noise = (
                    rng.normal(size=rgb.shape[:2])[:, :, None] if i % 4 == 1 else None
                )
                if noise is not None:
                    rgb = np.clip(rgb + noise * 2.5, 0, 255).astype(np.uint8)
                sid = [seed + 8, i, j]
                z = []
                for mode in MODES:
                    img = mask(rgb, mode, sid)
                    z.append(read(img))
                    if save_examples and i == 0 and j == 7:
                        Image.fromarray(img).save(output.parent / f"{mode}.png")
                rows.append((i, j, q.copy(), z))
            if i % 12 == 0:
                print("RGB", i, round(monotonic() - tic, 1), flush=True)
        ids, t, q, values = zip(*rows)
        np.savez_compressed(output, ids=ids, t=t, q=q, v=values, modes=MODES)
    finally:
        rig.close()


def compare(file, publish=False):
    with np.load(file) as z:
        q, v, modes = z["q"], z["v"], z["modes"]
    c = (q[:, 22:25] - lens.pos) @ lens.basis.T
    n = axis(q[:, 25:]) @ lens.basis.T
    pix = lens.project(
        q[:, None, 22:25]
        + axis(q[:, 25:])[:, None, :] * BANDS_MM[None, :, None] * 0.001
    )

    def summary(x):
        if not len(x):
            return None
        return {
            "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)),
            "peak": float(np.max(x)),
        }

    report = {"images_per_mode": len(q), "base_views": 1, "rows": {}}
    for j, mode in enumerate(modes):
        results = []
        for i, value in enumerate(v[:, j]):
            fit = observe(value)
            if fit is None:
                continue
            raw, points, res, ids = fit
            error = np.linalg.norm(points - pix[i], axis=-1).max()
            delta = 1000.0 * np.linalg.norm(raw[:3] - c[i])
            a = np.degrees(np.arccos(np.clip(raw[3:6] @ n[i], -1.0, 1.0)))
            code_order = (points[-1] - points[0]) @ (pix[i, -1] - pix[i, 0])
            results.append(
                [
                    delta,
                    a,
                    error,
                    res,
                    len(ids),
                    int(metric_pose(fit) is not None),
                    int(code_order <= 0.0),
                ]
            )
        r = np.array(results).reshape(-1, 7)
        accepted = r[r[:, 5] > 0.0]
        raw = v[:, j, [0, -1], :]
        ok = np.all(raw[:, :, 2] > 0, axis=1)
        naive_delta = (
            np.linalg.norm(raw[ok, :, :2] - v[ok, 0][:, [0, -1], :2], axis=-1).max(
                axis=1
            )
            if ok.any()
            else []
        )
        stat = {
            "uv_count": len(r),
            "uv_max_error_px": summary(r[:, 2]),
            "uv_over_2px": int(np.sum(r[:, 2] > 2.0)),
            "reversed": int(np.sum(r[:, 6])),
            "metric_count": len(accepted),
            "position_mm": summary(accepted[:, 0]),
            "axis_deg": summary(accepted[:, 1]),
            "metric_over_5mm_or_3deg": int(
                np.sum((accepted[:, 0] > 5.0) | (accepted[:, 1] > 3.0))
            ),
            "ungated_position_mm": summary(r[:, 0]),
            "ungated_axis_deg": summary(r[:, 1]),
            "ungated_over_5mm_or_3deg": int(np.sum((r[:, 0] > 5.0) | (r[:, 1] > 3.0))),
            "naive_two_patch_count": int(ok.sum()),
            "naive_shift_px": summary(naive_delta),
        }
        report["rows"][str(mode)] = stat
        print(
            mode,
            len(r),
            len(accepted),
            "bad",
            stat["uv_over_2px"],
            stat["reversed"],
            stat["metric_over_5mm_or_3deg"],
            "peak",
            np.round(r[:, 2].max(initial=0.0), 2),
            np.round(accepted[:, :2].max(0, initial=0.0), 2),
            flush=True,
        )
    if publish:
        DIR.mkdir(exist_ok=True, parents=True)
        (DIR / "occlusion.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(DIR / "occlusion.npz", v=v, modes=modes, q=q)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["fit", "val", "stress", "test"], default="fit")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--read", action="store_true")
    opt = ap.parse_args()
    file = CACHE / "mark" / f"{opt.split}.npz"
    if not opt.read:
        collect(
            opt.n,
            {"fit": 7812, "val": 8371, "stress": 310943, "test": 2148331}[opt.split],
            file,
            opt.split == "fit",
        )
    compare(file, opt.split == "test")
