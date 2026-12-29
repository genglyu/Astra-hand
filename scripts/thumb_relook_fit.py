"""Learn whether the original release will be recoverable, then choose a flick and a view."""

import argparse
import json
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_relook_actions import BANK, KEYS
from thumb_relook_data import EARLY, LATE, jobs
from thumb_relook_grasp import FIELDS, eligible


def archive(folder, split):
    cases = jobs(split)

    def read(name):
        with np.load(folder / f"{split}_{name}.npz") as z:
            # The pose buffers are only for rendering the observations.
            return {k: z[k] for k in z.files if k != "q"}

    loc, at18, px, extra, s, new, second = map(
        read, ["local", "release", "pixels", "urgent", "scores", "return", "new"]
    )
    seed = np.array([c[0] for c in cases])
    for r in loc, s:
        np.testing.assert_array_equal(r["seed"], seed)
    np.testing.assert_array_equal(s["keys"], KEYS)
    np.testing.assert_array_equal(new["keys"], FIELDS)
    assert s["scores"].shape == (len(seed), len(BANK), len(KEYS))
    f = loc["flags"]
    available = f[:, 0].astype(bool) & (f[:, 1] > 0) & at18["free"]
    first = px["rgb"][:, 0]
    valid = np.array([eligible(p) for p in first])
    np.testing.assert_array_equal(new["index"], np.flatnonzero(available & valid))
    return {
        "seed": seed,
        "first": first,
        "early": at18["x"],
        "available": available,
        "flags": f,
        "choices": px["choices"],
        "urgent": extra["rgb"],
        "allowed": valid,
        "ix": new["index"],
        "y": s["scores"],
        "regrasp": new["scores"],
        "x": loc["x"],
        "view": px["rgb"][:, 1:],
        "after": new["x"],
        "after_view": second["rgb"],
        "after_free": new["free"],
        "cases": cases,
    }


def risk_inputs(a, kind):
    x, v, w = a["early"], a["first"], a["urgent"]
    return {
        "contact": x,
        "first": v,
        "combined": np.c_[x, v],
        "extra": np.c_[x, v, w, w - v],
    }[kind]


def risk_models(train):
    ix = train["available"]
    label = 1 - train["y"][ix, 0, 1]
    return {
        k: forest(risk_inputs(train, k)[ix], label, trees=12, depth=5, leaf=6)
        for k in ("contact", "first", "combined", "extra")
    }


def risk(model, d, kind="combined"):
    ix = d["available"]
    score = np.zeros(len(ix))
    score[ix] = infer(model["risk"][kind], risk_inputs(d, kind)[ix])[:, 0]
    return score


def reclose(model, d, kind="combined"):
    return (risk(model, d, kind) > model["cutoff"]) & d["allowed"] & d["available"]


def validation(model, d):
    y = d["y"][:, 0, 1] == 0
    out = []
    for k in model["risk"]:
        v = risk(model, d, k)
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            a = (v > t) & d["available"]
            out.append(
                {
                    "kind": k,
                    "t": t,
                    "miss": int(sum(y & d["available"] & ~a)),
                    "false": int(sum(~y & a)),
                }
            )
    return out


def feature(x, first, choice, view=None):
    # choice is the already received advice. The step size and disturbance
    # distribution are deliberately not supplied. Inputs at +40 are frozen.
    q = np.concatenate((x, first, np.asarray(choice)[..., None]), axis=-1)
    if view is not None:
        return np.concatenate((q, view, view - first), axis=-1)
    return q


def prepare(d, again):
    if again:
        ix = d["ix"]
        x, view, y, free = d["after"], d["after_view"], d["regrasp"], d["after_free"]
    else:
        ix = np.flatnonzero(d["available"])
        x, view, y, free = d["x"][ix], d["view"][ix], d["y"][ix], d["flags"][ix, 2]
    a = d["first"][ix]
    c = d["choices"][ix]
    fields = [feature(x, a, c, w) for w in (None, view[:, 0], view[:, 1])]
    return ix, fields, y, free


def reviewers(fields, y, train, depth, trees, leaf):
    # A late observation can still alter the strike but cannot rewrite an earlier pulse.
    return [
        forest(x[train], y[train, :n], trees=trees, depth=depth, leaf=leaf)
        for x, n in zip(fields, [len(BANK), len(BANK), 8], strict=True)
    ]


def value(out):
    return out[:, :, 0] - 0.4 * (1 - out[:, :, 1]) - 0.4 * (1 - out[:, :, 2])


def train_skill(d, again):
    _, fields, y, free = prepare(d, again)
    return {"heads": reviewers(fields, value(y), np.flatnonzero(free), 8, 12, 5)}


def query(skill, x):
    return (
        skill["time"] if infer(skill["heads"][0], x).max() < skill["threshold"] else 0
    )


def decide(skill, x, first, choice, stamp=0, image=None, *, strike_only=False):
    if stamp and image is None:
        raise ValueError("missing requested exposure")
    if not stamp and image is not None:
        raise ValueError("unsolicited image")
    scores = infer(
        skill["heads"][(0, EARLY, LATE).index(stamp)],
        feature(x, first, choice, image),
    )
    # The late visual head was trained on the still feasible subset. A missing
    # late frame uses the same subset of the local head, never a past pulse.
    return int((scores[:8] if strike_only else scores).argmax())


def calibrate(skill, d, again, selected):
    ix, fields, y, free = prepare(d, again)
    use = (selected[ix] == again) & free.astype(bool)
    p = [infer(m, x) for m, x in zip(skill["heads"], fields, strict=True)]
    pred = np.array([r.argmax(1) for r in p]).T
    low = p[0].max(1)
    rows = []
    for j, stamp in enumerate([EARLY, LATE], 1):
        for t in [-2.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2.0]:
            h = np.where(low < t, j, 0)
            act = pred[np.arange(len(ix)), h]
            outcome = y[np.arange(len(ix)), act][use]
            rows.append(
                {
                    "time": stamp,
                    "threshold": t,
                    "ok": int(outcome[:, 0].sum()),
                    "miss": int(sum(outcome[:, 1] == 0)),
                    "unsafe": int(sum(outcome[:, 2] == 0)),
                    "frames": int(sum(h[use] > 0)),
                }
            )
    # The budget trades one completed spin for 50 extra frames, only
    # among candidates tied at the fewest restoration and limit failures.
    best = max(
        rows,
        key=lambda z: (
            -z["miss"],
            -z["unsafe"],
            50 * z["ok"] - z["frames"],
            -z["frames"],
        ),
    )
    skill.update(threshold=best["threshold"], time=best["time"], grid=rows)
    return rows[0], rows[10], rows[-1], best


def fit(folder):
    tr = archive(folder, "train")
    ca = archive(folder, "cal")
    model = {"risk": risk_models(tr)}
    grid = validation(model, ca)
    best = min(
        (a for a in grid if a["kind"] == "combined"),
        key=lambda a: (a["miss"], a["false"], abs(a["t"] - 0.5)),
    )
    model.update(cutoff=best["t"], risk_grid=grid)
    print("early decision", best, flush=True)
    selected = reclose(model, ca)
    for key, again in [("normal", False), ("return", True)]:
        m = train_skill(tr, again)
        print(key, calibrate(m, ca, again, selected), flush=True)
        model[key] = m
    (folder / "policy.json").write_text(
        json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    fit(p.parse_args().folder)
