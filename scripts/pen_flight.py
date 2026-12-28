"""Separate flight-only experiment. No extra launches in the three-attempt benchmark."""

import argparse
import json
from hashlib import sha256

import mujoco as mj
import numpy as np
from flight_estimator import balance, measure
from optics import RIG, Renderer
from pen_lab import BASE, FRAC, Q0, axis, configure, plant
from scipy.spatial.transform import Rotation
from spin_camera import VIEW

SHIFT = np.array([0.022, -0.034, 0.084])
LENS = RIG[VIEW]
GRAVITY = LENS.basis @ np.array([0.0, 0.0, -9810.0])
MS = np.arange(0, 161, 10)
OBS = BASE / "flight"


def launch(rng, slow):
    """Specify a release at the geometric center, independent of hidden ballast."""
    q = Q0.copy()
    q[:22] = [
        1.2,
        -0.17,
        0.38,
        -0.06,
        0.5,
        0.89,
        -0.03,
        1.1,
        0.65,
        0.89,
        0.0,
        1.1,
        0.65,
        0.89,
        0.04,
        1.1,
        0.65,
        0.04,
        0.89,
        0.1,
        1.1,
        0.65,
    ]
    q[22:25] = [0.021, -0.012, 0.215] + rng.uniform(-0.006, 0.006, 3)
    orient = Rotation.from_rotvec(rng.normal(0.0, 0.16, 3)) * Rotation.from_euler(
        "y", 1.63
    )
    q[25:] = orient.as_quat(scalar_first=True)
    w = LENS.basis[2] + rng.normal(size=3) * 0.48
    speed = rng.uniform(1.2, 4.0) if slow else rng.uniform(12.0, 26.0)
    world = speed * w / np.linalg.norm(w) * rng.choice([-1.0, 1.0])
    v = np.r_[
        rng.uniform(-0.08, 0.08, 2), rng.uniform(0.85, 1.08), orient.inv().apply(world)
    ]
    return q, v


def simulate(m, d, x, z):
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    q, v = x
    d.qpos[:] = q
    d.ctrl[:] = q[:22]
    d.qvel[22:] = v
    trace = [q.copy()]
    collision = None
    barrel = m.geom("barrel").id
    for t in range(1, 163):
        mj.mj_step(m, d)
        if np.any(d.contact.geom == barrel) and collision is None:
            collision = t
        trace.append(d.qpos.copy())
    assert abs(d.time - 0.162) < 1e-10 and not d.xfrc_applied.any()
    return np.stack(trace), collision


def view(rig, q):
    return rig.image(q, VIEW, shift=SHIFT, dense=True)[0]


def estimate(frames):
    result = np.full((len(frames), 6), np.nan)
    for j, im in enumerate(frames):
        fit = measure(im)
        if fit is not None:
            result[j] = fit
    return result


def report(obs, times, frequency):
    mask = times % (1000 // frequency) == 0
    ok = np.isfinite(obs[mask]).all(1).sum()
    val = balance(times[mask], obs[mask], GRAVITY)
    return {
        "n": int(ok),
        "c_mm": None if val is None else val[0],
        "excitation": None if val is None else val[1],
        "rms": None if val is None else val[2],
    }


def aggregate(rows):
    stats = {}
    for label in sorted({x["group"] for x in rows}):
        sel = [r for r in rows if r["group"] == label]
        stats[label] = {}
        for rate in ["25", "50", "100", "25blur"]:
            usable = [
                r for r in sel if not r["contact_ms"] and r[rate]["c_mm"] is not None
            ]
            error = np.array([abs(r[rate]["c_mm"] - r["z"][1]) for r in usable])
            signs = sum(r[rate]["c_mm"] * r["z"][1] > 0.0 for r in usable)
            stats[label][rate] = {
                "total": len(sel),
                "free": sum(r["contact_ms"] is None for r in sel),
                "accepted": len(usable),
                "correct_direction": int(signs),
                "mae_mm": float(error.mean()) if len(error) else None,
                "p90_mm": float(np.percentile(error, 90)) if len(error) else None,
            }
    return stats


def run(pairs, seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rig = Renderer()
    m = plant()
    m.opt.integrator = mj.mjtIntegrator.mjINT_RK4
    d = mj.MjData(m)
    rows = []
    rng = np.random.default_rng(seed)
    try:
        for group in ("opposite", "mixed", "slow"):
            for i in range(pairs):
                x = launch(rng, group == "slow")
                domain = (
                    [
                        rng.uniform(10.0, 19.0),
                        rng.uniform(5.0, 15.8),
                        rng.uniform(0.48, 0.9),
                        rng.uniform(0.285, 0.35),
                    ]
                    if group == "mixed"
                    else [14.0, 14.0, 0.70, FRAC]
                )
                for sign in [-1, 1]:
                    z = domain.copy()
                    z[1] *= sign
                    q, col = simulate(m, d, x, z)
                    optical = np.column_stack(
                        [
                            (q[MS, 22:25] - LENS.pos - SHIFT) @ LENS.basis.T * 1000.0,
                            axis(q[MS, 25:]) @ LENS.basis.T,
                        ]
                    )
                    frames = np.stack([view(rig, q[t]) for t in MS])
                    pts = estimate(frames)
                    blur = [frames[0]]
                    for k in range(4, len(MS), 4):
                        blur.append(
                            np.mean(
                                [frames[k]]
                                + [view(rig, q[MS[k] + b]) for b in (-2, -1, 1, 2)],
                                axis=0,
                            )
                            .round()
                            .astype(np.uint8)
                        )
                    row = {
                        "group": group,
                        "pair": i,
                        "z": z,
                        "contact_ms": col,
                        "release": np.r_[x[0], x[1]].tolist(),
                        "initial_rgb": sha256(frames[0].tobytes()).hexdigest(),
                        "ideal": report(optical, MS, 100),
                        "25blur": report(estimate(blur), MS[::4], 25),
                    }
                    for hz in (25, 50, 100):
                        row[str(hz)] = report(pts, MS, hz)
                    rows.append(row)
                    if i == 0:
                        np.savez_compressed(
                            folder / f"{group}_{sign:+d}.npz",
                            q=q,
                            frames=frames,
                            pixels_3d=pts,
                            z=z,
                            ms=MS,
                        )
                assert rows[-2]["initial_rgb"] == rows[-1]["initial_rgb"]
                if i % 16 == 0:
                    print(group, i, rows[-1]["25"], flush=True)
    finally:
        rig.close()
    stats = aggregate(rows)
    (folder / "result.json").write_text(
        json.dumps(
            {"seed": seed, "pairs_per_group": pairs, "metrics": stats, "tests": rows},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=127902)
    ap.add_argument("--out", default=OBS, type=type(OBS))
    opt = ap.parse_args()
    run(opt.pairs, opt.seed, opt.out)
