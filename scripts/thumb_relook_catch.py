"""After a recovered flick, can the hand still change the catch?

Measure at +235 ms, act at +245 ms. Keep the original spin, observation
history, end time, coast and acceptance windows. Only move the intercept.
"""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
from thumb_pause import PHOTO
from thumb_pause_data import visual
from thumb_pause_fit import frame
from thumb_relook_data import LATENCY, pool
from thumb_relook_fast import Fork
from thumb_relook_grasp import check
from thumb_relook_handover import OFFSETS, controls, starts
from thumb_relook_reflex import examples

SEE = 235
ACT = SEE + LATENCY
SHIFTS = (0, -28, -16, -8, 8, 16, 28, 42)
FIELDS = ("ok", "safe", "turn", "solo", "stable", "restored", "again", "ready")


def retime(u, launch, delay):
    if delay not in SHIFTS or len(u) < launch + 1040:
        raise ValueError("outside the timing library")
    # +280 through +473 form the original return. Pad on either side with
    # time spent at the same stationary command. No interpolation or jump.
    v = u.copy()
    ticks = np.arange(ACT, 1040)
    v[launch + ticks] = u[launch + np.minimum(ticks - delay, 1039)]
    if not np.array_equal(v[launch + ACT], u[launch + ACT]) or not np.array_equal(
        v[launch + 540 :], u[launch + 540 :]
    ):
        raise ValueError("retiming would cut across a moving segment")
    return v


def local(pad, encoder, launch):
    # Sampled tactile moments of the flick and subsequent thumb support.
    f = pad[launch + 1 : launch + 71]
    tail = pad[launch + 71 : launch + SEE + 1, 0]
    q = encoder[launch : launch + 71, :13]
    return np.r_[
        f.reshape(14, 5, 3).mean(1).ravel(),
        f.max(0),
        f.argmax(0),
        (f > 0.02).sum(0),
        tail.reshape(11, 15).mean(1),
        tail.max(),
        tail.std(),
        (tail > 0.02).sum(),
        q[40:45].mean(0) - q[:5].mean(0),
    ]


def observed(f, launch):
    end = launch + SEE
    st = f.s[f.sub - 1 : end * f.sub : f.sub]
    s = f.sensor
    enc = np.rint((st[:, :22] * 1e6 + s.error[1 : end + 1]) / 100) * 100
    pad = np.round(np.clip(s.jitter[1 : end + 1] + st[:, 65:68], 0, 20), 3)
    return local(pad, enc, launch - 1), st[-1, :29].copy()


def simulate(job):
    c, r = job
    seed, _, _, sub, delay, _ = c
    launch, action = int(r["launch"]), int(r["action"])
    u = controls(c, action)
    f = Fork(c, u, launch)
    start = copy(f.d)
    f.tick = launch + ACT
    f.pre = u[: f.tick]
    variants = [retime(u, launch, d) for d in SHIFTS]
    measured, poses, marks = [], [], []
    for delta in OFFSETS[:3]:
        f.d = copy(start)
        f.d.qvel[23] += delta * 0.001
        f.run(f.d, u, launch, f.tick)
        x, q = observed(f, launch)
        measured.append(x)
        poses.append(q)
        group = []
        for v in variants:
            a, t, sides = f.evaluate(v, True, 0, True)
            check(a, t, sides, f.sensor, PHOTO + delay, sub)
            np.testing.assert_array_equal(t["q"][(launch + SEE) * sub], q)
            group.append([a[k] for k in FIELDS])
        marks.append(group)
    return seed, sub, measured, poses, marks


def stimuli(folder, split):
    if split == "confirm":
        return list(starts(folder))
    if split == "fresh":
        from thumb_relook_fresh import selected

        return list(selected(folder))
    return list(examples(folder, split))


def verify(folder, split, pairs, data):
    n = len(pairs)
    assert data["y"].shape == (n, 3, len(SHIFTS), len(FIELDS))
    assert data["x"].shape[:2] == (n, 3) and np.isfinite(data["x"]).all()
    np.testing.assert_array_equal(data["shifts"], SHIFTS)
    np.testing.assert_array_equal(data["fields"], FIELDS)
    for i, (c, r) in enumerate(pairs):
        assert (c[0], c[3]) == (data["seed"][i], data["sub"][i])
        if "ok" in r:
            assert data["y"][i, 0, 0, 0] == int(r["ok"])
    if split in ("train", "cal"):
        with np.load(folder / (split + "_reflex.npz")) as v:
            prev = v["y"][np.arange(n), :, v["selected"]]
    elif split == "confirm":
        from thumb_relook_audit import rows

        prev = np.array(
            [
                [int(r[k][int(r["selected"])]) for k in ("nominal", "minus", "plus")]
                for r in rows(folder, "options.csv")
            ]
        )
    else:
        return
    np.testing.assert_array_equal(data["y"][:, :, 0, 0], prev)


def observe(job):
    seed, group = job
    rgb = np.full((len(group), 4), np.nan)
    for i, q in enumerate(group):
        pixels = visual(q, seed + 15000000)
        if pixels[0] is not None:
            rgb[i] = frame(pixels)
    return rgb


def collect(folder, split, w, images):
    pairs = stimuli(folder, split)
    path = folder / (split + "_catch.npz")
    if images:
        with np.load(path) as a:
            verify(folder, split, pairs, a)
            pixels = np.stack(list(w.map(observe, zip(a["seed"], a["q"], strict=True))))
            np.savez_compressed(
                folder / (split + "_catch_view.npz"),
                seed=a["seed"],
                sub=a["sub"],
                rgb=pixels,
            )
        print(split, len(pairs), np.isfinite(pixels).all(2).sum(), flush=True)
        return
    results = []
    for i, data in enumerate(w.map(simulate, pairs, buffersize=10)):
        results.append(data)
        if i % 30 == 0:
            print(split, i, flush=True)
    seed, sub, x, q, y = map(np.asarray, zip(*results, strict=True))
    data = {
        "seed": seed,
        "sub": sub,
        "x": x,
        "q": q,
        "y": y.astype(np.int8),
        "shifts": SHIFTS,
        "fields": FIELDS,
    }
    verify(folder, split, pairs, data)
    np.savez_compressed(path, **data)
    print(
        split, len(seed), y[:, 0, :, 0].sum(0), y[:, 0, :, 0].max(1).sum(), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+", choices=("train", "cal", "confirm", "fresh"))
    p.add_argument("--images", action="store_true")
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    with pool(args.jobs) as workers:
        for name in args.splits:
            collect(args.folder, name, workers, args.images)
