"""Study an optional last correction with only the hand's previous 60 ms of feedback.

Offline training labels require simulated perturbations. No pen observation,
step size or future contact is provided to the selector.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_pause import PHOTO, RETURN
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_data import pool
from thumb_relook_fast import Fork
from thumb_relook_fit import archive, decide, risk
from thumb_relook_grasp import H
from thumb_relook_handover import controls, remaining, starts
from thumb_relook_online import learned

LEAD = 10


def feedback(encoder, pad, now):
    # Disjoint 10 ms bins up through now, using the 13 active finger joints.
    q = encoder[now - 59 : now + 1, :13].reshape(6, 10, 13).mean(1)
    f = pad[now - 59 : now + 1, :3].reshape(6, 10, 3)
    return np.r_[
        q.ravel(), np.diff(q, axis=0).ravel(), f.mean(1).ravel(), f.std(1).ravel()
    ]


def measured(f, launch):
    t = launch - LEAD
    a = f.s[f.sub - 1 : t * f.sub : f.sub]
    s = f.sensor
    pad = np.round(np.clip(s.jitter[1 : t + 1] + a[:, 65:68], 0, 20), 3)
    q = np.rint((a[:, :22] * 1e6 + s.error[1 : t + 1]) / 100) * 100
    return feedback(q, pad, t - 1)


def examples(folder, split):
    assert split in ("train", "cal")
    d = archive(folder, split)
    model = learned(folder)
    ok = risk(model, d) > model["cutoff"]
    for k, i in enumerate(d["ix"]):
        if not ok[i]:
            continue
        assert d["after_free"][k]
        case = d["cases"][i]
        action = decide(model["return"], d["after"][k], d["first"][i], d["choices"][i])
        yield case, {"launch": PHOTO + case[4] + H + RETURN, "action": action}


def exercise(job):
    r, x = remaining(job, observe=measured)
    y = np.array([list(r[k]) for k in ("nominal", "minus", "plus")], dtype=np.int8)
    return r["seed"], r["sub"], r["selected"], x, y


def collect(folder, splits, n):
    with pool(n) as w:
        for split in splits:
            data = []
            for i, r in enumerate(
                w.map(exercise, examples(folder, split), buffersize=8)
            ):
                data.append(r)
                if i % 20 == 0:
                    print(split, i, flush=True)
            seed, sub, original, x, y = map(np.asarray, zip(*data, strict=True))
            assert y.shape == (len(x), 3, 7)
            np.savez_compressed(
                folder / (split + "_reflex.npz"),
                seed=seed,
                sub=sub,
                selected=original,
                x=x,
                y=y,
            )


def strike(action):
    # A thumb pulse may have already occurred. Preserve it and change only
    # the index-finger correction. A regrip resets the planned shift to zero.
    return action - 1 if 1 <= action <= 7 else 3


def compare(y, given, picked):
    i = np.arange(len(y))
    base, revised = [y[i, :, col] for col in (given, picked)]
    result = {"n": len(i), "changed": int(sum(picked != given))}
    for key, x, z in [
        ("nominal", base[:, 0], revised[:, 0]),
        ("three", base.min(1), revised.min(1)),
    ]:
        w, l, p = difference(z, x)
        result.update(
            {
                key + "_base": int(x.sum()),
                key: int(z.sum()),
                key + "_gain": w,
                key + "_loss": l,
                key + "_p": p,
            }
        )
    return result


def select(scores, index, margin):
    # Can be evaluated with either a batch or a single record.
    current = np.take_along_axis(scores, np.asarray(index)[..., None], axis=-1)[..., 0]
    return np.where(scores.max(-1) > current + margin, scores.argmax(-1), index)


def fit(folder):
    data = []
    for k in ("train", "cal"):
        with np.load(folder / (k + "_reflex.npz")) as z:
            data.append(dict(z))
        d = data[-1]
        assert list(zip(d["seed"], d["sub"], d["selected"], strict=True)) == [
            (c[0], c[3], strike(r["action"])) for c, r in examples(folder, k)
        ]
    train, cal = data
    assert not set(train["seed"]) & set(cal["seed"])
    # Give equal weight to passing the complete three-point test and to the
    # average number of passed points. Include all the original failures.
    y = train["y"]
    target = 0.5 * y.min(1) + 0.5 * y.mean(1)
    model = forest(train["x"], target, trees=32, depth=6, leaf=4)
    p = infer(model, cal["x"])
    base = cal["selected"]
    grid = [
        {"margin": m} | compare(cal["y"], base, select(p, base, m))
        for m in (0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 1.0)
    ]
    best = max(
        (r for r in grid if r["nominal"] >= r["nominal_base"]),
        key=lambda r: (r["three"], r["nominal"], -r["changed"], r["margin"]),
    )
    result = {
        "grid": grid,
        "margin": best["margin"],
        "model": model,
        "delay_before_flick_ms": LEAD,
        "validation": {
            "unit": "all selected regrips, paired within a step size",
            "primary": "passes at all three velocities with same strike, retain nominal count",
            "exploration": [6240000, 6242400, 6240480],
            "fresh": [6260000, 6262400, 6260480],
        },
    }
    file = folder / "reflex.json"
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    if file.is_file():
        assert file.read_text() == raw
    else:
        file.write_text(raw)
    print("cal", best)
    return result


@lru_cache
def policy(folder):
    return json.loads((folder / "reflex.json").read_text())


def choose(bundle, x, action):
    p = infer(bundle["model"], x)
    return int(select(p, strike(action), bundle["margin"]))


def reconstruct(pair):
    c, r = pair
    start = int(r["launch"])
    f = Fork(c, controls(c, int(r["action"])), start)
    return measured(f, start)


def report(folder, x, scan):
    model = policy(folder)
    y = np.array(
        [[list(r[k]) for k in ("nominal", "minus", "plus")] for r in scan],
        dtype=np.int8,
    )
    p = infer(model["model"], x)
    old = np.array([int(r["selected"]) for r in scan])
    new = select(p, old, model["margin"])
    results = []
    for sub in (1, 2, 4):
        g = np.array([int(r["sub"]) == sub for r in scan])
        for mode, k in (("unconditional", p.argmax(1)), ("selective", new)):
            results.append({"sub": sub, "policy": mode} | compare(y[g], old[g], k[g]))
    return results


def explore(folder, n):
    pairs = list(starts(folder))
    labels = rows(folder, "options.csv")
    for (c, r), target in zip(pairs, labels, strict=True):
        assert (c[0], c[3], strike(int(r["action"]))) == tuple(
            int(target[k]) for k in ("seed", "sub", "selected")
        )
    with pool(n) as w:
        x = np.stack(list(w.map(reconstruct, pairs)))
    np.savez_compressed(folder / "confirm_reflex.npz", x=x)
    table = report(folder, x, labels)
    write_csv(folder / "reflex_summary.csv", table)
    for item in table:
        print(item)


def fresh(folder, n):
    from thumb_relook_fresh import selected

    with pool(n) as w:
        pairs = list(selected(folder))
        records = list(w.map(exercise, pairs, buffersize=10))
    seed, sub, given, x, y = map(np.asarray, zip(*records, strict=True))
    model = policy(folder)
    p = infer(model["model"], x)
    picked = select(p, given, model["margin"])
    labels = [int(r["ok"]) for _, r in pairs]
    np.testing.assert_array_equal(y[np.arange(len(given)), 0, given], labels)
    np.savez_compressed(
        folder / "fresh_reflex.npz", seed=seed, sub=sub, selected=given, x=x, y=y
    )
    out = []
    for b in (1, 2, 4):
        g = sub == b
        for name, ix in (("unconditional", p.argmax(1)), ("selective", picked)):
            out.append({"sub": b, "policy": name} | compare(y[g], given[g], ix[g]))
    write_csv(folder / "fresh_reflex.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="*")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--explore", action="store_true")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    if a.splits:
        collect(a.folder, a.splits, a.jobs)
    if a.fit:
        fit(a.folder)
    if a.explore:
        explore(a.folder, a.jobs)
    if a.fresh:
        fresh(a.folder, a.jobs)
