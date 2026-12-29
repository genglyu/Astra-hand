"""Retune the flick after a second grasp. The original 120 ms return is replayed."""

import argparse
from pathlib import Path

import numpy as np
from thumb_pause import PHOTO
from thumb_relook_actions import BANK, apply
from thumb_relook_data import EARLY, LATE, LATENCY, jobs, local, photo, pool, released
from thumb_relook_fast import Fork
from thumb_relook_grasp import FIELDS, H, check, regrip

# Only this variant covered the full development range of both time steps.
UNIVERSAL = 6


def compute(case):
    delay, sub = case[4], case[3]
    reply = PHOTO + delay
    second = reply + H
    start = second + EARLY + LATENCY
    z = regrip(delay, UNIVERSAL)
    f = Fork(case, z, start)
    s = f.sensor
    st = f.s[sub - 1 : start * sub : sub]
    s.encoder[1 : start + 1] = (
        np.rint((st[:, :22] * 1e6 + s.error[1 : start + 1]) / 100) * 100
    )
    rows = []
    for j, act in enumerate(BANK):
        # Correct the same targets as in the first release. The flick
        # offset is relative to the same strike at the new launch time.
        cmd = apply(z, act, second)
        r, t, sides = f.evaluate(cmd, True, 0, True)
        check(r, t, sides, s, reply, sub)
        if j == 0:
            q = t["q"][np.array([PHOTO, second + EARLY, second + LATE]) * sub]
            x = local(s, second)
            free = released(s.pad, second)
        rows.append([r[k] for k in FIELDS])
    return rows, q, x, free


def collect(folder, k, n, images):
    a = np.load(folder / f"{k}_grip.npz")
    ix = a["index"]
    cases = jobs(k)
    with pool(n) as w:
        if images:
            q = np.load(folder / f"{k}_return.npz")["q"]
            rgb = np.array(
                list(
                    w.map(
                        photo,
                        [(cases[i][0], v, 1) for i, v in zip(ix, q, strict=True)],
                        chunksize=4,
                    )
                )
            )
            np.testing.assert_allclose(
                rgb[:, 0], np.load(folder / f"{k}_pixels.npz")["rgb"][ix, 0]
            )
            np.savez_compressed(folder / f"{k}_new.npz", rgb=rgb[:, 1:])
        else:
            rows, q, x, free = zip(*w.map(compute, [cases[i] for i in ix]))
            np.testing.assert_array_equal(
                np.asarray(rows)[:, 0], a["scores"][:, UNIVERSAL]
            )
            np.savez_compressed(
                folder / f"{k}_return.npz",
                q=q,
                x=x,
                free=free,
                index=ix,
                scores=rows,
                keys=FIELDS,
            )
    print(k, len(ix), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--images", action="store_true")
    a = p.parse_args()
    for k in a.splits:
        collect(a.folder, k, a.jobs, a.images)
