"""Snapshot after the fingers have begun leaving the pen. No ground truth enters the branch."""

import argparse
from pathlib import Path

import numpy as np
from thumb_pause import PHOTO, plan
from thumb_pause_online import ready
from thumb_relook_data import branch, frame, jobs, pool, visual
from thumb_relook_fast import Fork

URGENT = 18


def input_at(sensor, reply):
    end = reply + URGENT
    span = sensor.pad[reply + 1 : end + 1]
    q = sensor.encoder
    return np.r_[
        reply - PHOTO,
        sensor.pad[PHOTO : reply + 1].min(0),
        sensor.pad[reply - 9 : reply + 1].mean(0),
        span[:9].mean(0),
        span[9:].mean(0),
        span.max(0),
        (span[:, 1:] > 0.02).sum(0),
        q[end - 2 : end + 1, :13].mean(0) - q[reply - 2 : reply + 1, :13].mean(0),
    ]


def snapshot(case, *, quantized=False):
    if not branch(case):
        return np.zeros(29), np.zeros(31), False
    reply = PHOTO + case[4]
    tick = reply + URGENT
    sub = case[3]
    z = plan(True, case[4])
    if quantized:
        z = np.rint(z * 1e9) / 1e9
    f = Fork(case, z, tick)
    s = f.sensor
    signals = f.s[sub - 1 : tick * sub : sub]
    s.pad[1 : tick + 1] = np.round(
        np.clip(s.jitter[1 : tick + 1] + signals[:, 65:68], 0, 20), 3
    )
    s.encoder[1 : tick + 1] = (
        np.rint((signals[:, :22] * 1e6 + s.error[1 : tick + 1]) / 100) * 100
    )
    return f.d.qpos.copy(), input_at(s, reply), ready(s.pad[tick - 4 : tick + 1])


def image(job):
    q, seed = job
    if not q.any():
        return np.full(4, np.nan)
    v = visual(q, seed + 14000000)
    return frame(v) if v[0] is not None else np.full(4, np.nan)


def run(folder, splits, images, n):
    with pool(n) as w:
        for split in splits:
            items = jobs(split)
            if images:
                q = np.load(folder / f"{split}_release.npz")["q"]
                rgb = np.stack(
                    list(
                        w.map(
                            image,
                            [(v, c[0]) for v, c in zip(q, items, strict=True)],
                            chunksize=4,
                        )
                    )
                )
                np.savez_compressed(folder / f"{split}_urgent.npz", rgb=rgb)
                print(split, np.isfinite(rgb).all(1).sum(), flush=True)
            else:
                q, x, ok = zip(*w.map(snapshot, items, chunksize=2))
                np.savez_compressed(folder / f"{split}_release.npz", q=q, x=x, free=ok)
                print(split, sum(ok), sum(map(branch, items)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--images", action="store_true")
    a = p.parse_args()
    run(a.folder, a.splits, a.images, a.jobs)
