"""Recover old zero-wait outcomes and independently re-observe the two grips."""

import argparse
from pathlib import Path

import numpy as np
from thumb_defer_render import image as visual
from thumb_defer_render import shared_pool
from thumb_defer_sim import data, save, schedule, verify
from thumb_defer_source import CLOCKS, LENSES, ROOM, camera, inputs
from thumb_pause import PHOTO
from thumb_pause_fit import advise, frame
from thumb_relook_data import pool, prior
from thumb_relook_fast import Fork
from thumb_relook_grasp import H
from thumb_relook_rust import SCALE, integers
from thumb_room_policy import decide, finish, frozen


def reobserve(pair):
    # The extra frame is a diagnostic treatment. It is never used at r.
    case, first = pair
    camera()
    seed, _, _, sub, delay, _ = case
    r = PHOTO + delay + H
    f = Fork(case, integers(schedule(delay, 0)) / SCALE, r)
    original = frame(visual(f.s[PHOTO * sub - 1, :29].copy(), seed + 11000000))
    label = advise(prior(), True, original)
    np.testing.assert_array_equal(np.r_[original, label], first)
    pixels = visual(f.d.qpos.copy(), seed + 17000000)
    return frame(pixels) if pixels[0] is not None else np.full(4, np.nan)


def frames(folder, stage, n, shared=False):
    work = inputs(folder, stage)
    with (shared_pool if shared else pool)(n) as w:
        values = []
        for i, extra in enumerate(w.map(reobserve, work, buffersize=4 * n), 1):
            values.append(extra)
            if i % 100 == 0 or i == len(work):
                print("frame", stage, i, len(work), flush=True)
    save(
        folder / f"{stage}_view.npz",
        seed=[c[0] for c, _ in work],
        sub=[c[3] for c, _ in work],
        original=[first for _, first in work],
        extra=values,
    )


def compare_zero(d, stage):
    names = ("practice", "calibration") if stage == "practice" else ("assessment",)
    m = frozen(ROOM)
    found = set()
    index = {
        (int(s), int(t)): i
        for i, (s, t) in enumerate(zip(d["seed"], d["sub"], strict=True))
    }
    assert len(index) == len(d["seed"])
    for name in names:
        a = data(ROOM / f"{name}.npz")
        for j, key in enumerate(zip(a["seed"], a["sub"], strict=True)):
            if key not in index:
                continue
            i = index[key]
            assert i not in found
            found.add(i)
            assert d["history"][i] == a["history"][j] and d["hold"][i, 0, 4] == 1
            x = a["x"][j]
            np.testing.assert_array_equal(d["x"][i, 0], x)
            for k, method in enumerate(LENSES):
                p, _ = decide(m, method, x)
                finger = finish(m, p, x, a["late"][j, p])
                np.testing.assert_array_equal(d["picks"][i, 0, k], [p, finger])
                for field in ("hand", "late"):
                    np.testing.assert_array_equal(d[field][i, 0, k], a[field][j, p])
                # Current travel starts before release. Old travel began at +50.
                np.testing.assert_array_equal(
                    d["grid"][i, 0, k, :, :-1], a["grid"][j, p, finger, :, :-1]
                )
    assert len(found) == len(index)
    return len(found)


def validate(folder, stage):
    d = data(folder / f"{stage}.npz")
    v = data(folder / f"{stage}_view.npz")
    verify(d, inputs(folder, stage))
    for k in ("seed", "sub"):
        np.testing.assert_array_equal(d[k], v[k])
    np.testing.assert_array_equal(d["signal"][:, 0, :5], v["original"])
    np.testing.assert_array_equal(d["clocks"], CLOCKS)
    np.testing.assert_array_equal(d["lenses"], LENSES)
    assert v["extra"].shape == (len(d["seed"]), 4)
    assert np.all(np.isfinite(v["extra"]).all(1) | np.isnan(v["extra"]).all(1))
    if stage != "test":
        print("zero", stage, compare_zero(d, stage), flush=True)
    print(
        "paired frames",
        stage,
        len(v["seed"]),
        int(np.isfinite(v["extra"]).all(1).sum()),
        flush=True,
    )
    return d, v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("stage", nargs="+", choices=("practice", "cal", "test"))
    p.add_argument("--frames", action="store_true")
    p.add_argument("--shared-camera", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    for stage in a.stage:
        if a.frames:
            frames(a.folder, stage, a.jobs, a.shared_camera)
        else:
            validate(a.folder, stage)
