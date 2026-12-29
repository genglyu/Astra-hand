"""Matched starts. The first look and the decision to pinch use the frozen pause skill."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_pause import PHOTO
from thumb_pause_data import MODES, simulate, visual
from thumb_pause_data import cases as old_cases
from thumb_pause_fit import REPORT as PREVIOUS
from thumb_pause_fit import advise, frame, gate
from thumb_pause_online import ready

REPORT = PREVIOUS.parent / "thumb_relook"
EARLY = 40
LATE = 100
LATENCY = 10
SPLITS = {
    "pilot": (6200000, 48),
    "train": (6210000, 400),
    "cal": (6220000, 120),
    "test": (6230000, 200),
    "fine": (6230000, 80),
    "confirm": (6240000, 800),
    "confirm_fine": (6240000, 160),
    "cue": (6250000, 400),
    "fresh": (6260000, 800),
    "fresh_fine": (6260000, 160),
    "tolerance": (6270000, 800),
    "pair": (6280000, 800),
    "room": (6300000, 1600),
}


@lru_cache
def prior():
    return json.loads((PREVIOUS / "policy.json").read_text())["shared"]


def cases(split, sub):
    if split == "old":
        yield from old_cases("shared", sub)
        return
    base, n = SPLITS[split]
    for i in range(n):
        for j, (lo, hi) in enumerate(((30, 90), (90, 180), (180, 551))):
            seed = base + 3 * i + j
            rng = np.random.default_rng([seed, 174])
            delay = int(rng.integers(lo, hi))
            eta = max(10, delay + int(rng.normal(0, 25)))
            yield seed, ("draft", "mix")[i % 2], MODES[(i // 2) % 4], sub, delay, eta


def jobs(split):
    subs = (4,) if split in ("fine", "confirm_fine", "fresh_fine") else (1, 2)
    return [case for sub in subs for case in cases(split, sub)]


def pool(j):
    return ProcessPoolExecutor(j, mp_context=mp.get_context("spawn"))


def branch(case):
    # For collecting counterfactual data only. Assert the shared tree gives
    # the same result on the actual measured prefix in collect and online.
    return int(case[-1] > 89)


def allowed(pad, reply):
    return pad[PHOTO : reply + 1, 1:].min() > 0.02


def local(sensor, reply):
    """At reply+40. All signals match the resolution of the original servo."""
    z = sensor.pad
    e = sensor.encoder
    c = z[PHOTO : reply + 1]
    post = z[reply + 1 : reply + EARLY + 1]
    grip = e[reply - 9 : reply + 1, :13].mean(0)
    drift = grip - e[PHOTO - 9 : PHOTO + 1, :13].mean(0)
    after = e[reply + EARLY - 4 : reply + EARLY + 1, :13].mean(0)
    return np.r_[
        reply - PHOTO,
        c[:10].mean(0),
        c[-10:].mean(0),
        c.min(0),
        post.reshape(4, 10, 3).mean(1).ravel(),
        post.min(0),
        post.max(0),
        (post[:, 1:] > 0.02).sum(0),
        sensor.trim[:13],
        drift,
        after - grip,
    ]


def released(pad, reply):
    return ready(pad[reply + EARLY - 4 : reply + EARLY + 1])


def capture(case):
    _seed, _group, _mode, sub, _delay, eta = case
    hold = branch(case)
    r, t, s, _w = simulate(case, hold, 0)
    assert gate(prior(), s.early(eta)) == hold
    mid = r["reply"]
    stamps = [r["photo"], mid + EARLY, mid + LATE] if hold else [r["photo"]] * 3
    x = local(s, mid) if hold else np.zeros_like(local(s, PHOTO + 50))
    return (
        x,
        t["q"][np.array(stamps) * sub],
        (hold, r["contact_ok"], int(hold and released(s.pad, mid))),
    )


def photo(job):
    seed, q, hold = job
    raw = np.full((3, 4), np.nan)
    for i in range(3 if hold else 1):
        pixels = visual(q[i], seed + (11 + i) * 1000000)
        if pixels[0] is not None:
            raw[i] = frame(pixels)
    return raw


def images(folder, split, n):
    items = jobs(split)
    with np.load(folder / f"{split}_local.npz") as obs:
        q = obs["q"]
        flags = obs["flags"]
    with pool(n) as workers:
        rgb = np.array(
            list(
                workers.map(
                    photo,
                    [
                        (c[0], v, h)
                        for c, v, (h, _, _) in zip(items, q, flags, strict=True)
                    ],
                    chunksize=4,
                )
            )
        )
    if not np.isfinite(rgb[:, 0]).all():
        raise ValueError("missing first frame")
    choices = np.array(
        [advise(prior(), h, y[0]) for (h, _, _), y in zip(flags, rgb, strict=True)]
    )
    if split == "old":
        for b, a in enumerate(np.split(choices, 2), 1):
            old = np.load(PREVIOUS / f"shared_{b}.npz")["rgb"]
            np.testing.assert_array_equal(
                a,
                [
                    advise(prior(), branch(c), r[branch(c)])
                    for c, r in zip(cases(split, b), old, strict=True)
                ],
            )
    np.savez_compressed(folder / f"{split}_pixels.npz", rgb=rgb, choices=choices)
    print(split, len(items), np.isfinite(rgb).all(2).sum(0), flush=True)


def observe(folder, split, n):
    folder.mkdir(parents=True, exist_ok=True)
    items = jobs(split)
    with pool(n) as workers:
        xx, qq, ff = zip(*workers.map(capture, items))
    np.savez_compressed(
        folder / f"{split}_local.npz", x=xx, q=qq, flags=ff, seed=[c[0] for c in items]
    )
    print(split, len(items), np.sum(ff, axis=0), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", nargs="+")
    p.add_argument("--images", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    for split in a.split:
        (images if a.images else observe)(a.folder, split, a.jobs)
