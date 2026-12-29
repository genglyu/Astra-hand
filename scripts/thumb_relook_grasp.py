"""A bounded attempt to regrip during release. All times are in ms."""

import argparse
import json
from copy import copy
from functools import lru_cache
from pathlib import Path

import hand
import numpy as np
from thumb_pause import PHOTO, plan
from thumb_relook_actions import KEYS
from thumb_relook_data import LATENCY, jobs, pool
from thumb_relook_early import URGENT
from thumb_relook_fast import Fork

T = URGENT + LATENCY
H = 100
FILE = Path(__file__).resolve().parents[1] / "controls/thumb_relook_grasp.json"
# Variant and index finger offset in mrad.
GRIPS = [(a, b) for a in range(3) for b in (0.0, -0.7, 0.7)]
FIELDS = KEYS + ("again", "sensed", "span_mm", "min_force")


@lru_cache
def vectors():
    return np.array(json.loads(FILE.read_text()))


@lru_cache
def init(i, t):
    case = jobs("pilot")[i]
    z = plan(True, case[4])
    start = PHOTO + case[4] + t
    return Fork(case, z, start), z, start


def eligible(first):
    # Limit the regrip branch to the region covered by the pilot.
    return first[2] < -0.40 or first[1] < 243.7


def regrip(delay, k):
    a, b = GRIPS[k]
    return motion(plan(True, delay, b), PHOTO + delay + T, vectors()[a])


def supported(pad, reply):
    return pad[reply + H - 24 : reply + H + 1, 1:].min() > 0.02


def check(row, t, sides, sensor, reply, sub):
    i, j = (reply + H - 25) * sub, (reply + H) * sub
    load = sides[i:j].min()
    span = np.linalg.norm(np.ptp(t["q"][i : j + 1, 22:25], axis=0)) * 1e3
    again = int(load > 0.005 and span < 1)
    sensed = int(supported(sensor.pad, reply))
    row.update(again=again, sensed=sensed, span_mm=span, min_force=load)
    row["ok"] *= again * sensed


def batch(case):
    sub, delay = case[3:5]
    reply = PHOTO + delay
    f = Fork(case, plan(True, delay), reply + T)
    out = []
    for i, (_, b) in enumerate(GRIPS):
        r, t, sides = f.evaluate(regrip(delay, i), True, b, True)
        check(r, t, sides, f.sensor, reply, sub)
        out.append([r[k] for k in FIELDS])
    return out


def collect(folder, split, n):
    x = np.load(folder / f"{split}_local.npz")["flags"]
    y = np.load(folder / f"{split}_pixels.npz")["rgb"][:, 0]
    free = np.load(folder / f"{split}_release.npz")["free"]
    ix = np.flatnonzero(x[:, 0] & x[:, 1] & free & np.array([eligible(p) for p in y]))
    cases = jobs(split)
    with pool(n) as w:
        scores = np.array(list(w.map(batch, [cases[i] for i in ix])))
    np.savez_compressed(
        folder / f"{split}_grip.npz", index=ix, scores=scores, keys=FIELDS
    )
    print(split, len(ix), flush=True)


def motion(z, t, x):
    p = t - T
    a = np.r_[z[:t], np.tile(z[p - 1], (H - T, 1)), z[p:]]
    axes = [5, 6, 9, 10]
    val = x[:8].reshape(2, 4) * [0.07, 0.026, 0.04, 0.016] + np.array(
        [[0.43, 0.137, 0.845, 0.132], [0.854, -0.028, 0.78, 0.203]]
    )
    a[t : t + 12, axes] = val[0]
    a[t + 12 : t + 24, axes] = val[1]
    a[t + 24 : t + H - T, axes] += x[8:12] * [0.018, 0.009, 0.012, 0.009]
    for y, k in zip(x[12:20].reshape(4, 2), np.array_split(np.arange(t, t + H - T), 4)):
        a[k[:, None], [0, 3]] += y[None, :] * 0.04
    return a


def physics(i, x, stage=1):
    f, z, t = init(i, T)
    sub = f.sub
    cmd = motion(z, t, x)
    p = t - T
    end = p + H
    d = copy(f.d)
    f.run(d, cmd, t, end + (120 if stage == 2 else 0))
    s = f.s
    a = s[(end - 25) * sub : end * sub]
    pos = a[:, 22:25] * 1e3
    angle = hand.axis(a[:, 25:29])[:, 1:] * 57
    load = a[:, 61:64]
    goal = s[p * sub - 1, :13].copy()
    goal[[5, 6, 9, 10]] = [0.759, 0.006, 0.804, 0.1955]
    w = np.zeros(13)
    w[[0, 3, 5, 6, 9, 10]] = np.array([0.06, 0.06, 0.055, 0.15, 0.07, 0.16])
    e = (a[-1, :13] - goal) * 1e3
    early = s[t * sub : end * sub]

    def norm(z):
        return np.linalg.norm(z)

    cost = (
        np.mean(np.linalg.norm((pos - [70.08, 15.55, 135.08]) * [1, 1.5, 2], axis=-1))
        + 1.3 * norm(angle[-1] - [-0.04, -0.55])
        + norm(w * e)
        + 0.045 * norm(a[-1, 51:54] * 1000)
        + norm(a[-1, 29:42]) * 0.5
    )
    cost += (
        3 * (load[:, 1:] < 0.06).mean()
        + 0.55 * norm(load[:, 1:].mean(0) - 0.4)
        + max(0, early[:, 62:64].max() - 6) * 0.25
        + max(0, -1.8 - early[:, 60].min() * 1e3) * 5
    )
    if stage == 2:
        last = s[(end + 120) * sub - 1]
        cost = (
            cost * 0.5
            + norm(last[22:25] * 1e3 - [70.1, 14.75, 135.04])
            + norm(hand.axis(last[25:29])[1:] * 57 - [0, -0.5]) * 1.3
            + norm(last[51:54] * 1e3 - [0, -16, 0]) * 0.04
            + max(0, 0.08 - last[61]) * 16
        )
    return cost


def search(k):
    import cma

    sets = [[34, 269], [11, 177], [47, 191]]
    inds = sets[k]
    x = np.zeros(20)
    x[12:] = np.array([-2.6, 1.7, 1, -0.75, 0.7, -0.5, -0.3, 0.35]) * (0.22 + 0.2 * k)
    for stage, count, sigma in [(1, 96, 0.62), (2, 64, 0.22)]:
        es = cma.CMAEvolutionStrategy(
            x,
            sigma,
            {
                "seed": 945 + k + stage,
                "popsize": 16,
                "verbose": -9,
                "bounds": [-3.8, 3.8],
            },
        )
        for gen in range(count):
            xs = es.ask()
            ys = [np.mean([physics(i, v, stage) for i in inds]) for v in xs]
            es.tell(xs, ys)
            if gen % 20 == 0:
                print(k, stage, gen, es.best.f, flush=True)
        x = es.best.x
    return x.tolist()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="*")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--search", action="store_true")
    a = p.parse_args()
    if a.search:
        with pool(3) as w:
            (a.folder / "grasp.json").write_text(
                json.dumps(list(w.map(search, range(3))), indent=2) + "\n"
            )
    for split in a.splits:
        collect(a.folder, split, a.jobs)
