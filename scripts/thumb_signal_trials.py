"""Test each correction on the same 634 starts and externally specified ticks."""

import argparse
import json
from pathlib import Path

import numpy as np
from thumb_defer_fit import sha
from thumb_defer_sim import HOLD, bundle, data, save
from thumb_defer_source import CLOCKS, ROOM, collect, new_rows
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS
from thumb_room_sim import EFFECTS, HANDOFF, STEPS
from thumb_signal_motion import ARMS, CONTACT, ZERO, Signal, pulse
from thumb_signal_practice import RECORD

BASE = 6340000
COUNT = 4800
INNER = tuple(t for t in range(21) if t not in CLOCKS)
DEST = ROOM.parent / "thumb_signal"
BATCH = 12


def starts(folder):
    return new_rows(folder, base=BASE, count=COUNT)


def pairs(folder):
    return [
        (c, np.array(json.loads(row["observation"])))
        for c, row, reached in starts(folder)
        if reached
    ]


def frozen(folder):
    raw = json.loads((folder / "pulse.json").read_text())
    if raw["study"] != json.loads(json.dumps(RECORD)) or raw["previous"] != sha(
        ROOM / "policy.json"
    ):
        raise ValueError("unexpected model")
    for file in ("choose.npz", "search.npz"):
        if raw["practice"][file] != sha(folder / file):
            raise ValueError("practice evidence changed")
    params = [tuple(raw["params"][name]) for name in ARMS]
    if params[0] != ZERO:
        raise ValueError("the reference was modified")
    for q in params:
        pulse(q)
    return params


def eligible(d):
    return (d["grid"][..., 0] == 1).all((1, 3))


def worklist(folder, extra):
    work = pairs(folder)
    if not extra:
        return work, CLOCKS
    d = data(folder / "cues.npz")
    ids = np.flatnonzero(eligible(d).any(1))
    return [work[k] for k in ids], INNER


def branch(job):
    pair, times, params = job
    current = Signal(*pair)
    # Kept for the separate proposal experiment. They are not inputs to
    # the externally cued corrections, which are already fixed.
    preview = current.observations[:2].copy()
    results = [current.compare(t, params, details=True) for t in times]
    return {
        "seed": pair[0][0],
        "sub": pair[0][3],
        "history": int(current.history),
        "preview": preview,
        **bundle(results),
    }


def check(d, pairs, times, params):
    for k, v in {
        "clocks": times,
        "arms": ARMS,
        "steps": STEPS,
        "held": HOLD,
        "effects": EFFECTS,
        "handoff": HANDOFF,
        "contact": CONTACT,
        "params": params,
    }.items():
        np.testing.assert_array_equal(d[k], v)
    keys = np.array([(c[0], c[3]) for c, _ in pairs])
    assert d["preview"].shape == (len(pairs), 2, 95)
    assert np.isfinite(d["preview"]).all()
    for k in (0, 1):
        np.testing.assert_array_equal(d["preview"][:, k, :5], [v for _, v in pairs])
    np.testing.assert_array_equal(np.c_[d["seed"], d["sub"]], keys)
    assert len(set(map(tuple, keys))) == len(keys)
    assert d["grid"].shape == (
        len(pairs),
        len(times),
        len(ARMS),
        len(STEPS),
        len(EFFECTS),
    )
    ok = d["grid"][..., 0] == 1
    issued = d["hand"][..., 0] == 1
    valid = (
        (d["hand"][..., 1] == 1)
        & (d["history"][:, None] == 1)
        & (d["hold"][..., 3] == 1)
        & issued
    )
    np.testing.assert_array_equal(
        ok, valid[:, :, None, None] & (d["grid"][..., 1:5] == 1).all(-1)
    )
    known = np.broadcast_to(issued[:, :, None, None], ok.shape)
    for value in (d["grid"][..., 1], d["contacts"][..., 0]):
        np.testing.assert_array_equal(np.isfinite(value), known)
    assert not (
        (d["hold"][..., 6] != np.array(times)) & (d["hold"][..., 0] > 0.02)
    ).any()
    assert (d["hold"][..., 6] <= np.array(times)).all()
    for i, p in enumerate(params):
        for j in range(i):
            if tuple(p) == tuple(params[j]):
                for key in ("grid", "contacts"):
                    np.testing.assert_array_equal(d[key][:, :, i], d[key][:, :, j])


def run(folder, n, extra):
    params = frozen(folder)
    work, times = worklist(folder, extra)
    if not work:
        raise ValueError("no eligible starts")
    key = "inner" if extra else "cues"
    parts = folder / "parts"
    parts.mkdir(exist_ok=True, parents=True)
    chunks = []
    meta = {
        "clocks": times,
        "arms": ARMS,
        "steps": STEPS,
        "held": HOLD,
        "effects": EFFECTS,
        "handoff": HANDOFF,
        "contact": CONTACT,
        "params": params,
    }
    with pool(n) as w:
        for i in range(0, len(work), BATCH):
            path = parts / f"{key}_{i:05}.npz"
            group = work[i : i + BATCH]
            if path.exists():
                part = data(path)
            else:
                records = [(x, times, params) for x in group]
                part = bundle(list(w.map(branch, records))) | meta
                save(path, **part)
            check(part, group, times, params)
            chunks.append(part)
            print(key, i + len(group), len(work), flush=True)
    z = {k: np.concatenate([g[k] for g in chunks]) for k in chunks[0] if k not in meta}
    check(z | meta, work, times, params)
    save(folder / f"{key}.npz", **z, **meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "stage", choices=("starts", "cues", "inner", "verify-starts"), nargs="+"
    )
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    for phase in a.stage:
        if phase in ("starts", "verify-starts"):
            collect(
                a.folder,
                a.jobs,
                SUBSTEPS,
                True,
                phase == "verify-starts",
                base=BASE,
                count=COUNT,
            )
        else:
            run(a.folder, a.jobs, phase == "inner")
