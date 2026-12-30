"""Refine only the physics after a chosen launch. No further policy decisions.

The counterfactuals start from the same live decision, physical state, servo
history and velocity intervention. A change to a contact solver's timestep is
a sensitivity check, not a reference answer or an executable intervention.
"""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_data import pool
from thumb_room_census import reached
from thumb_room_grid import dataset, load
from thumb_room_policy import choices, frozen, parameters
from thumb_room_sim import EFFECTS, STEPS, Start

NATIVE = 2
# Time after the launch in ms and physics steps per control tick.
SCHEDULE = ((290, 2), (290, 4), (70, 4), (33, 4), (0, 4), (0, 8))
STUDY = ("old", "plain", "options", "compact")


def history(f, tick, sub):
    """Present an already measured prefix to the existing fixed-rate grader.

    Keep every native sample and its weight. Pose and pivot are paired at the
    *start* of the physics interval, even though the buffer stores the pose at
    the end. Loads and velocities describe intervals. Duplicates are for scoring
    only. The engine continues directly from MjData and never sees this array.
    """
    if sub < f.sub or sub % f.sub:
        raise ValueError("expected an integer refinement")
    scale = sub // f.sub
    end = tick * sub
    buf = np.empty((len(f.s) * scale, f.s.shape[1]))
    prior = f.s[: tick * f.sub]
    buf[:end] = np.repeat(prior, scale, axis=0)
    if scale > 1:
        q = np.vstack((f.initial, prior[:, :29]))
        buf[:end, :29] = np.repeat(q, scale, axis=0)[1 : end + 1]
    return buf


def resume(s, j, delta, cut, sub, *, keep=False):
    """Fork a single controller history at launch. Change physics at launch + cut."""
    if (cut, sub) not in SCHEDULE or s.sub != NATIVE or delta not in STEPS:
        raise ValueError("unsupported diagnostic")
    if not s.transition[0]:
        raise ValueError("vetoed")
    z = s.options[j]
    tick = s.launch + cut
    later = copy(s)
    f = later.f = copy(s.f)
    f.m, f.d, f.sensor = copy(f.m), copy(f.d), copy(f.sensor)
    f.sensor.pad = f.sensor.pad.copy()
    f.s = f.s.copy()
    assert f.tick == s.launch and np.array_equal(f.pre, z[: s.launch])
    f.d.qvel[23] = s.v0 + delta / 1000
    if cut:
        f.run(f.d, z, s.launch, tick)
    f.s = history(f, tick, sub)
    f.m.opt.timestep = 0.001 / sub
    later.sub = f.sub = sub
    later.case = f.case = (*s.case[:3], sub, *s.case[4:])
    f.tick, f.pre = tick, z[:tick]
    later.v0 = float(f.d.qvel[23])
    return later.run(j, 0, keep=keep)


def run(job):
    folder, item, planned = job
    s = Start(*item)
    m = frozen(folder)
    scores = np.full((len(STUDY), len(SCHEDULE), len(STEPS), len(EFFECTS)), np.nan)
    scores[..., 0] = 0
    cache = {}
    for i, (p, j) in enumerate(planned):
        coeff = parameters(m, p, s.x)
        key = coeff, j
        if key not in cache:
            if s.handoff(coeff)[0]:
                scores[i] = np.array(
                    [[resume(s, j, d, t, sub) for d in STEPS] for t, sub in SCHEDULE]
                )
            cache[key] = scores[i]
        else:
            scores[i] = cache[key]
    return scores


def reference(d, m):
    ix = np.flatnonzero(d["sub"] == NATIVE)
    native = {k: d[k][ix] for k in ("x", "late")}
    planned = np.stack([choices(m, name, native) for name in STUDY], axis=1)
    i = ix[:, None]
    p, j = np.moveaxis(planned, -1, 0)
    hand = d["hand"][i, p]
    return {
        "seed": d["seed"][ix],
        "planned": planned,
        "methods": np.array(STUDY),
        "schedule": np.array(SCHEDULE),
        "offsets": np.array(STEPS),
        "effects": np.array(EFFECTS),
        "baseline": d["grid"][i, p, j],
        "ready": hand[..., 0] == 1,
        "valid": (hand[..., :2].min(-1) == 1) & d["history"][i],
    }


def verify(data, ref):
    for k, v in ref.items():
        np.testing.assert_array_equal(data[k], v)
    g = data["scores"]
    assert g.shape == (*ref["ready"].shape, len(SCHEDULE), len(STEPS), len(EFFECTS))
    # Even the nominal split is an independent physics integration here.
    np.testing.assert_array_equal(g[:, :, 0], ref["baseline"])
    ready = ref["ready"]
    assert np.isfinite(g[ready]).all() and np.isin(g[ready][..., :5], (0, 1)).all()
    assert np.isnan(g[~ready][..., 1:]).all()
    np.testing.assert_array_equal(
        g[..., 0], ref["valid"][..., None, None] & (g[..., 1:5] == 1).all(-1)
    )
    return g


def collect(folder, n):
    ref = reference(dataset(folder, "assessment"), frozen(folder))
    dest = folder / "refine.npz"
    if dest.exists():
        verify(load(dest), ref)
        return
    pairs = reached(folder, [NATIVE])
    np.testing.assert_array_equal([c[0] for c, r in pairs], ref["seed"])
    scratch = folder / "chunks"
    scratch.mkdir(exist_ok=True)
    pieces = []
    with pool(n) as w:
        for i in range(0, len(pairs), 24):
            sl = slice(i, i + 24)
            batch = pairs[sl]
            part = {
                k: v[sl]
                if k in ("seed", "planned", "baseline", "ready", "valid")
                else v
                for k, v in ref.items()
            }
            path = scratch / f"room_refine_{i:04}.npz"
            if not path.exists():
                jobs = [
                    (folder, item, a)
                    for item, a in zip(batch, part["planned"], strict=True)
                ]
                scores = np.stack(list(w.map(run, jobs)))
                tmp = path.with_suffix(".writing.npz")
                np.savez_compressed(tmp, **part, scores=scores)
                verify(load(tmp), part)
                tmp.replace(path)
            pieces.append(verify(load(path), part))
            print("refine", i + len(batch), len(pairs), flush=True)
    data = ref | {"scores": np.concatenate(pieces)}
    verify(data, ref)
    np.savez_compressed(dest, **data)


def summarize(folder, out):
    ref = reference(dataset(folder, "assessment"), frozen(folder))
    g = verify(load(folder / "refine.npz"), ref)
    stats = []
    for i, name in enumerate(STUDY):
        ok = g[:, i, ..., 0] == 1
        three = ok.all(-1)
        for k, (t, sub) in enumerate(SCHEDULE):
            y = g[:, i, k]
            stats.append(
                {
                    "method": name,
                    "n": len(y),
                    "after_ms": t,
                    "sub": sub,
                    "nominal": int(ok[:, k, 0].sum()),
                    "nominal_changes": int((ok[:, k, 0] != ok[:, 0, 0]).sum()),
                    "three": int(three[:, k].sum()),
                    "gains": int((three[:, k] & ~three[:, 0]).sum()),
                    "losses": int((~three[:, k] & three[:, 0]).sum()),
                    "kept_so_far": int(three[:, : k + 1].all(1).sum()),
                    "unknown": int((~ref["ready"][:, i]).sum()),
                    "any_limit": int((y[..., 1] == 0).any(-1).sum()),
                    **{
                        key + "_three": int((y[..., pos] == 1).all(-1).sum())
                        for pos, key in enumerate(EFFECTS[2:5], 2)
                    },
                }
            )
    write_csv(out / "refine.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.run:
        collect(a.folder, a.jobs)
    summarize(a.folder, a.folder)
