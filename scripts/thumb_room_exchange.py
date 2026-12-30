"""Does giving a preparation the other preparation's pen velocity rescue it?

Diagnostic interventions in simulation only. The action and sensor histories
remain frozen. We replace the free pen's velocity just before launch, without
copying hand positions, pen pose, grasp, contact impulses or solver state.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS, reached
from thumb_room_grid import dataset, load
from thumb_room_motion import N
from thumb_room_policy import choices, frozen
from thumb_room_rank import library
from thumb_room_sim import EFFECTS, FINGERS, STEPS, Start

PAIR = ("plain", "pose")
MODES = ("lateral", "translation", "rigid")


def rotation(quat):
    a = np.empty(9)
    mj.mju_quat2Mat(a, np.ascontiguousarray(quat))
    return a.reshape(3, 3)


def replace(mode, recipient, donor):
    """Each record contains the free joint quaternion and the six velocities.
    Angular free-joint velocities use local axes. Transfer them via world axes.
    """
    v = recipient[4:].copy()
    if mode == "lateral":
        v[1] = donor[5]
    elif mode == "translation":
        v[:3] = donor[4:7]
    elif mode == "rigid":
        v[:3] = donor[4:7]
        v[3:] = rotation(recipient[:4]).T @ (rotation(donor[:4]) @ donor[7:])
    else:
        raise ValueError("unexpected intervention")
    return v


def branches(s, v):
    """Keep the same prior, command library, perturbations and original grading."""
    before = s.f.d.qvel.copy()
    try:
        s.f.d.qvel[22:] = v
        s.v0 = float(v[1])
        return np.array([[s.run(j, d) for d in STEPS] for j in FINGERS])
    finally:
        s.f.d.qvel[:] = before
        s.v0 = float(before[23])


def group(job):
    item, params = job
    s = Start(*item)
    qv, hand, base = [], [], []
    for p in params:
        h = s.handoff(p)
        hand.append(h)
        qv.append(np.r_[s.f.d.qpos[25:29], s.f.d.qvel[22:]])
        if h[0]:
            base.append(s.run(N, 0))
        else:
            base.append(np.r_[0, np.full(len(EFFECTS) - 1, np.nan)])
    g = np.full((2, len(MODES), len(FINGERS), len(STEPS), len(EFFECTS)), np.nan)
    # Only compare when both preparations passed the tactile check.
    if all(h[0] for h in hand):
        for i, p in enumerate(params):
            np.testing.assert_array_equal(s.handoff(p), hand[i])
            for k, mode in enumerate(MODES):
                g[i, k] = branches(s, replace(mode, qv[i], qv[1 - i]))
            np.testing.assert_array_equal(s.run(N, 0), base[i])
    return {
        "hand": np.array(hand),
        "qv": np.array(qv),
        "base": np.array(base),
        "grid": g,
    }


def meta(d, interval):
    columns = [list(d["profiles"]).index(name) for name in PAIR]
    return {
        "seed": d["seed"][interval],
        "sub": d["sub"][interval],
        "profiles": d["profiles"][columns],
        "modes": np.array(MODES),
        "effects": np.array(EFFECTS),
        "offsets": np.array(STEPS),
        "params": d["params"][np.array(columns) - 1],
    }


def verify(d, run, interval=slice(None)):
    for k, expected in meta(d, interval).items():
        np.testing.assert_array_equal(run[k], expected)
    indices = [list(d["profiles"]).index(name) for name in PAIR]
    original = d["grid"][interval][:, indices]
    h = d["hand"][interval][:, indices]
    np.testing.assert_array_equal(run["base"], original[:, :, N, 0])
    np.testing.assert_array_equal(run["hand"], h)
    qv = run["qv"]
    assert qv.shape == (len(h), 2, 10)
    np.testing.assert_allclose(
        np.linalg.norm(qv[..., :4], axis=-1), 1, atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(qv[..., 4:7] * 1000, h[..., 10:13])
    np.testing.assert_array_equal(qv[..., 7:], h[..., 13:16])
    g = run["grid"]
    use = h[..., 0].min(1) == 1
    assert g.shape == (len(h), 2, len(MODES), len(FINGERS), len(STEPS), len(EFFECTS))
    assert np.isnan(g[~use]).all() and np.isfinite(g[use]).all()
    assert np.isin(g[use][..., :5], (0, 1)).all()
    valid = (h[use, :, 1] == 1) & d["history"][interval][use, None]
    np.testing.assert_array_equal(
        g[use][..., 0], valid[..., None, None, None] & (g[use][..., 1:5] == 1).all(-1)
    )
    return use, original


def collect(folder, n):
    d = dataset(folder, "assessment")
    dest = folder / "exchange.npz"
    if dest.exists():
        verify(d, load(dest))
        return
    pairs = reached(folder)
    bank = library(folder)
    params = [bank[name] for name in PAIR]
    scratch = folder / "chunks"
    scratch.mkdir(exist_ok=True)
    chunks = []
    with pool(n) as w:
        for i in range(0, len(pairs), 48):
            sl = slice(i, i + 48)
            path = scratch / f"exchange_{i:04}.npz"
            if not path.exists():
                batch = list(w.map(group, [(r, params) for r in pairs[sl]]))
                raw = {k: np.stack([r[k] for r in batch]) for k in batch[0]}
                tmp = path.with_suffix(".writing.npz")
                np.savez_compressed(tmp, **meta(d, sl), **raw)
                tmp.replace(path)
            data = load(path)
            verify(d, data, sl)
            chunks.append(data)
            print("exchange", i + len(pairs[sl]), len(pairs), flush=True)
    result = meta(d, slice(None))
    for k in ("hand", "base", "qv", "grid"):
        result[k] = np.concatenate([a[k] for a in chunks])
    verify(d, result)
    np.savez_compressed(dest, **result)


def summarize(folder, out):
    d, m = dataset(folder, "assessment"), frozen(folder)
    trials = load(folder / "exchange.npz")
    use, original = verify(d, trials)
    results = []
    for i, name in enumerate(PAIR):
        p, j = choices(m, name, d).T
        assert (d["profiles"][p] == name).all()
        for sub in SUBSTEPS:
            sl = use & (d["sub"] == sub)
            n = int(sl.sum())
            delta = np.abs(np.diff(trials["hand"][sl, :, 11], axis=1))
            base = original[sl, i]
            possible = base[..., 0].all(-1).any(-1)
            for k, label in enumerate(("unchanged", *MODES)):
                g = base if not k else trials["grid"][sl, i, k - 1]
                common = g[..., 0].all(-1)
                available = common.any(-1)
                picked = g[np.arange(n), j[sl]]
                results.append(
                    {
                        "sub": sub,
                        "recipient": name,
                        "intervention": label,
                        "reached": int((d["sub"] == sub).sum()),
                        "n": n,
                        "median_abs_vy_change_mm_s": round(float(np.median(delta)), 5)
                        if k
                        else 0,
                        "available": int(available.sum()),
                        "count": int(common.sum()),
                        "gained": int((available & ~possible).sum()),
                        "lost": int((possible & ~available).sum()),
                        "any_nominal": int(g[:, :, 0, 0].max(1).sum()),
                        "nominal": int(picked[:, 0, 0].sum()),
                        "three": int(picked[..., 0].min(1).sum()),
                        "any_limit": int((picked[..., 1] == 0).any(1).sum()),
                    }
                )
    write_csv(out / "exchange.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--run", action="store_true")
    a = parser.parse_args()
    if a.run:
        collect(a.folder, a.jobs)
    summarize(a.folder, a.folder)
