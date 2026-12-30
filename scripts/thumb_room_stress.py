"""Use an unchanged selected action at six intermediate velocities and in gusts.

Every perturbation is applied after the last decision. Extra wind is a change in
the simulator's ambient air flow, never an imposed change to the pen velocity.
"""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_data import pool
from thumb_relook_grasp import check
from thumb_room_census import SUBSTEPS, reached
from thumb_room_grid import dataset, load
from thumb_room_policy import METHODS, choices, frozen, parameters
from thumb_room_sim import DENSE, EFFECTS, STEPS, Start, trajectory_length

GUST = (-0.4, 0.4)
WINDOW = 40
MID = DENSE[len(STEPS) :]


def wind(s, j, change):
    """Apply a 40 ms pulse to world-y air velocity. Restore the original branch."""
    if not s.transition[0] or s.launch < 220 or change not in (0, *GUST):
        raise ValueError("invalid gust trial")
    f, z = s.f, s.options[j]
    before, tick, pre, flow = f.d, f.tick, f.pre, f.flow.copy()
    assert tick == s.launch and np.array_equal(pre, z[:tick])
    end = tick + WINDOW
    d = copy(before)
    d.qvel[23] = s.v0
    try:
        f.flow[1, 1] += change
        f.run(d, z, tick, end)
        f.flow[:] = flow
        f.d, f.tick, f.pre = d, end, z[:end]
        r, t, sides = f.evaluate(z, True, 0, True)
        check(r, t, sides, f.sensor, s.reply, s.sub)
        assert r["sensed"] and r["contact_ok"]
        assert bool(r["again"] and r["clamped"]) == s.history
        assert (r["ready"], r["restored"]) == tuple(s.transition[:2])
        r["travel"] = trajectory_length(t["q"][s.begin * s.sub :])
        return np.array([r[k] for k in EFFECTS])
    finally:
        f.flow[:] = flow
        f.d, f.tick, f.pre = before, tick, pre


def stress(job):
    folder, item, planned = job
    model = frozen(folder)
    s = Start(*item)
    output = np.full((len(planned), len(MID) + 1 + len(GUST), len(EFFECTS)), np.nan)
    output[:, :, 0] = 0
    cache = {}
    for i, (profile, finger) in enumerate(planned):
        # Reuse only the exact same trajectory, regardless of which method chose it.
        p = parameters(model, profile, s.x)
        key = p, finger
        if key not in cache:
            if s.handoff(p)[0]:
                a = [s.run(finger, d) for d in MID]
                b = [wind(s, finger, w) for w in (0, *GUST)]
                output[i] = np.stack(a + b)
            cache[key] = output[i]
        else:
            output[i] = cache[key]
    return output


def manifest(d, m):
    return {
        "seed": d["seed"],
        "sub": d["sub"],
        "methods": np.array(METHODS),
        "planned": np.stack([choices(m, method, d) for method in METHODS], axis=1),
        "mid": np.array(MID),
        "wind": np.array((0, *GUST)),
        "duration_ms": np.array(WINDOW),
        "effects": np.array(EFFECTS),
    }


def verify(data, d, ref):
    for key, val in ref.items():
        np.testing.assert_array_equal(val, data[key])
    extra = data["extra"]
    n, m, _ = ref["planned"].shape
    assert extra.shape == (n, m, len(MID) + 1 + len(GUST), len(EFFECTS))
    k = np.arange(n)[:, None]
    p, j = np.moveaxis(ref["planned"], -1, 0)
    hand = d["hand"][k, p]
    ready = hand[..., 0] == 1
    expected = d["grid"][k, p, j]
    # Rerun the nominal branch with a split at launch +40 ms.
    np.testing.assert_array_equal(extra[..., len(MID), :], expected[..., 0, :])
    assert np.isfinite(extra[ready]).all()
    assert np.isin(extra[ready][..., :5], (0, 1)).all()
    assert np.isnan(extra[~ready][..., 1:]).all()
    good = (hand[..., :2].min(-1) == 1) & d["history"][:, None]
    np.testing.assert_array_equal(
        extra[..., 0], good[..., None] & (extra[..., 1:5] == 1).all(-1)
    )
    return np.concatenate([expected, extra], axis=2)


def summarize(folder, out):
    d = dataset(folder, "assessment")
    ref = manifest(d, frozen(folder))
    table = verify(load(folder / "stress.npz"), d, ref)
    stats = []
    for sub in SUBSTEPS:
        ix = d["sub"] == sub
        old = table[ix, METHODS.index("old"), :, 0] == 1
        old_nine = old[:, : len(DENSE)].all(1)
        old_all = old.all(1)
        for i, method in enumerate(METHODS):
            a = table[ix, i]
            success = a[:, :, 0] == 1
            dense, gust = success[:, : len(DENSE)], success[:, len(DENSE) :]
            three = dense[:, : len(STEPS)].all(1)
            nine = dense.all(1)
            both = gust.all(1)
            # Every veto is retained as an unknown. No later branch is run.
            seen = np.isfinite(a[:, 0, 1])
            limit = a[:, :, 1] == 0
            stats.append(
                {
                    "sub": sub,
                    "method": method,
                    "n": len(a),
                    "unknown": (~seen).sum(),
                    "nominal": success[:, 0].sum(),
                    "three": three.sum(),
                    "nine": nine.sum(),
                    "holes": (three & ~nine).sum(),
                    "gusts": both.sum(),
                    "gusts_only": (~three & both).sum(),
                    "three_only": (three & ~both).sum(),
                    "all": (nine & both).sum(),
                    "nine_gains": (nine & ~old_nine).sum(),
                    "nine_losses": (~nine & old_nine).sum(),
                    "all_gains": (nine & both & ~old_all).sum(),
                    "all_losses": (~(nine & both) & old_all).sum(),
                    "any_limit_dense": limit[:, : len(DENSE)].any(1).sum(),
                    "any_limit_wind": limit[:, len(DENSE) :].any(1).sum(),
                }
            )
    write_csv(out / "stress.csv", stats)
    return table


def collect(folder, n):
    d = dataset(folder, "assessment")
    pairs = reached(folder)
    ref = manifest(d, frozen(folder))
    dest = folder / "stress.npz"
    if dest.exists():
        verify(load(dest), d, ref)
        return
    scratch = folder / "chunks"
    scratch.mkdir(exist_ok=True)
    pieces = []
    with pool(n) as w:
        for lo in range(0, len(pairs), 48):
            sl = slice(lo, lo + 48)
            path = scratch / f"room_stress_{lo:04}.npz"
            part = {
                k: v[sl] if k in ("seed", "sub", "planned") else v
                for k, v in ref.items()
            }
            if not path.exists():
                work = [
                    (folder, p, pj)
                    for p, pj in zip(pairs[sl], part["planned"], strict=True)
                ]
                extra = np.stack(list(w.map(stress, work)))
                tmp = path.with_suffix(".writing.npz")
                np.savez_compressed(tmp, extra=extra, **part)
                tmp.replace(path)
            a = load(path)
            verify(a, {k: d[k][sl] for k in ("grid", "hand", "history")}, part)
            pieces.append(a["extra"])
            print("stress", lo + len(pairs[sl]), len(pairs), flush=True)
    all_trials = dict(extra=np.concatenate(pieces), **ref)
    verify(all_trials, d, ref)
    np.savez_compressed(dest, **all_trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.run:
        collect(a.folder, a.jobs)
    summarize(a.folder, a.folder)
