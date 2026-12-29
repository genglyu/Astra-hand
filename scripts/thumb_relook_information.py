"""Offline comparison of information sets for predicting disturbance tolerance.

Use a second set of physical starts after the 627 diagnostic. Neither simulated
state nor the score is made available to any action policy or release decision.
"""

import argparse
import json
from pathlib import Path

import hand
import numpy as np
from relook_policy import forest, infer
from thumb_pause_data import write_csv
from thumb_relook_data import pool
from thumb_relook_fast import Fork
from thumb_relook_handover import controls, starts
from thumb_relook_pair import dataset, observed
from thumb_relook_reflex import LEAD, examples, measured, strike
from thumb_relook_tolerance import development, frozen, inputs

SOURCES = ("local", "pose10", "motion10", "motion0", "local_step", "motion10_step")
PROTOCOL = {
    "question": "predict passing all three among nominal successes, before a hidden speed change",
    "development": ["train", "cal", "confirm"],
    "assessment": "628, original local policy, all executed post-regrip comparisons on the two main integration steps",
    "primary": "paired difference of ROC area: adding exact pen pose and velocity at T-10 vs local at T-10, per step",
    "secondary": "adding pen pose only at T-10, all at T, step-specific fits",
    "sources": SOURCES,
    "local_inputs": "strike choice, joint and pad feedback from T-69 to T-10 inclusive",
    "privileged_inputs": "pen centre, directed axis, three world linear and three free-joint angular velocity components before perturbation",
    "effect_on_control": "none",
    "seed": 91743,
    "draws": 5000,
}


def state(row):
    return np.r_[
        1000 * row[22:25], hand.axis(row[25:29]), 1000 * row[51:54], row[54:57]
    ]


def recover(job):
    c, r = job
    t = int(r["launch"])
    a = int(r["action"])
    f = Fork(c, controls(c, a), t)
    hint = inputs(measured(f, t), strike(a))
    earlier = state(f.s[(t - LEAD) * c[3] - 1])
    current = state(f.s[t * c[3] - 1])
    np.testing.assert_array_equal(current, state(np.r_[f.d.qpos, f.d.qvel]))
    return c[0], c[3], hint, earlier, current


def sources(x, earlier, current):
    assert x.shape == (len(x), 186) and current.shape == earlier.shape == (len(x), 12)
    return {
        "local": x,
        "pose10": np.c_[x, earlier[:, :6]],
        "motion10": np.c_[x, earlier],
        "motion0": np.c_[x, current],
    }


def traces(items, n):
    with pool(n) as w:
        seed, sub, x, earlier, current = map(
            np.stack, zip(*w.map(recover, items, buffersize=3 * n), strict=True)
        )
    return seed, sub, sources(x, earlier, current)


def fit(folder, n):
    def records():
        for split in ("train", "cal"):
            yield from examples(folder, split)
        for c, r in starts(folder):
            if c[3] != 4:
                yield c, r

    seed, sub, x = traces(records(), n)
    data = [development(folder, k) for k in PROTOCOL["development"]]
    ids, original, y = (np.concatenate(z) for z in zip(*data, strict=True))
    np.testing.assert_array_equal(ids, seed)
    np.testing.assert_array_equal(original, x["local"])
    assert not (set(seed) & set(range(6280000, 6282400)))
    ok = y[:, 0].astype(bool)
    robust = y.min(1)
    out = {"protocol": PROTOCOL, "n": len(seed), "nominal": int(ok.sum()), "models": {}}
    for k in SOURCES:
        separate = k.endswith("_step")
        for s in (1, 2) if separate else (None,):
            use = ok & (sub == s) if separate else ok
            name = k + str(s) if separate else k
            model = forest(
                x[k.removesuffix("_step")][use], robust[use], trees=32, depth=5, leaf=8
            )
            if k == "local":
                assert model == frozen(folder)["models"]["conditional"]
            out["models"][name] = {"n": int(use.sum()), "model": model}
    text = json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
    path = folder / "information.json"
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    print({k: v["n"] for k, v in out["models"].items()})


def policy(folder):
    data = json.loads((folder / "information.json").read_text())
    assert data["protocol"] == json.loads(json.dumps(PROTOCOL))
    return data["models"]


def examine(folder, n):
    models = policy(folder)
    work = [
        (c, r)
        for c, r in observed(folder, "assessment")
        if c[3] != 4 and r["status"] == "launched"
    ]
    seed, sub, x = traces(work, n)
    scores = np.empty((len(seed), len(SOURCES)))
    for j, k in enumerate(SOURCES):
        separate = k.endswith("_step")
        for s in (1, 2):
            use = sub == s
            f = models[k + str(s) if separate else k]["model"]
            scores[use, j] = infer(f, x[k.removesuffix("_step")][use])[:, 0]
    assert np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
    np.savez_compressed(
        folder / "information.npz",
        seed=seed,
        sub=sub,
        x=x["local"],
        earlier=x["motion10"][:, -12:],
        current=x["motion0"][:, -12:],
        scores=scores,
    )


def compare(y, score, s):
    pos = score[y, :]
    neg = score[~y, :]
    if min(len(pos), len(neg)) == 0:
        raise ValueError("need positive and negative trials")
    a, b = pos[:, None, :], neg[None, :, :]
    wins = (a > b) + 0.5 * (a == b)
    auc = wins.mean((0, 1))
    rng = np.random.default_rng([PROTOCOL["seed"], s])
    n = PROTOCOL["draws"]
    i = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=n)
    j = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=n)
    # Common resampled starts for all scores. Repeated visits count once per draw.
    samp = np.stack(
        [((i @ w) * j).sum(1) / w.size for w in wins.transpose(2, 0, 1)], axis=1
    )
    lo, hi = np.quantile(samp - samp[:, 0, None], [0.025, 0.975], axis=0)
    return np.c_[auc, auc - auc[0], lo, hi]


def summarize(folder):
    models = policy(folder)
    with np.load(folder / "information.npz") as z:
        seed, sub, score = z["seed"], z["sub"], z["scores"]
        x = sources(z["x"], z["earlier"], z["current"])
    d = dataset(folder, "assessment")
    keep = np.array(
        [
            r["status"] == "launched" and c[3] != 4
            for c, r in observed(folder, "assessment")
        ]
    )
    np.testing.assert_array_equal(
        np.c_[seed, sub], np.c_[d["seed"][keep], d["sub"][keep]]
    )
    y = d["y"][np.flatnonzero(keep), d["base"][keep]]
    assert not y[:, 3].any()
    for s in (1, 2):
        for j, k in enumerate(SOURCES):
            m = models[k + str(s) if k.endswith("_step") else k]["model"]
            p = infer(m, x[k.removesuffix("_step")][sub == s])[:, 0]
            np.testing.assert_array_equal(p, score[sub == s, j])
        valid = (sub == s) & (y[:, 0] == 1)
        target = y[valid, 1] == 1
        for k, res in zip(SOURCES, compare(target, score[valid], s), strict=True):
            yield {
                "sub": s,
                "method": k,
                "n": int(sum(sub == s)),
                "nominal": len(target),
                "three": int(target.sum()),
                **dict(
                    zip(
                        ("auc", "change", "low", "high"),
                        np.round(res, 4).tolist(),
                        strict=True,
                    )
                ),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.fit:
        fit(a.folder, a.jobs)
    if a.run:
        examine(a.folder, a.jobs)
    if not a.fit:
        write_csv(a.folder / "information.csv", list(summarize(a.folder)))
