"""Learn which intercept to use after a regrip and when it is worth looking."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_pause_data import visual
from thumb_pause_fit import frame
from thumb_relook_catch import ACT, FIELDS, SEE, SHIFTS, local, retime


def archive(folder, split):
    with np.load(folder / f"{split}_catch.npz") as raw:
        # The simulator pose buffer is for rendering only.
        d = {k: raw[k] for k in ("seed", "sub", "x", "y")}
        np.testing.assert_array_equal(raw["fields"], FIELDS)
        np.testing.assert_array_equal(raw["shifts"], SHIFTS)
    with np.load(folder / f"{split}_catch_view.npz") as v:
        for k in ("seed", "sub"):
            np.testing.assert_array_equal(v[k], d[k])
        d["rgb"] = v["rgb"]
    return d


def development(folder):
    # The old confirmation rounds are development data for this new question.
    # Keep every noise realization of a seed on the same side. No 0.25 ms labels.
    c = archive(folder, "confirm")
    c_id = c["seed"] < 6241800
    result = []
    for name, mask in (("train", c_id), ("cal", ~c_id)):
        first = archive(folder, name)
        data = {}
        for k, a in first.items():
            v = np.concatenate([a, c[k][mask & (c["sub"] < 4)]])
            data[k] = v if k in ("seed", "sub") else v.reshape(-1, *v.shape[2:])
        result.append(data)
    assert not set(result[0]["seed"]) & set(result[1]["seed"])
    return result


def models(train):
    y = train["y"].astype(float)
    value = y[:, :, 0] - 0.5 * (1 - y[:, :, 1])
    x, rgb = train["x"], train["rgb"]
    good = np.isfinite(rgb).all(1)
    return {
        "touch": forest(x, value, trees=24, depth=7, leaf=6),
        "vision": forest(rgb[good], value[good], trees=24, depth=7, leaf=6),
        "fixed": int(value.mean(0).argmax()),
    }


def preferences(bundle, x):
    p = infer(bundle["touch"], x)
    a = p.argmax(-1)
    a = np.where(p.max(-1) > p[..., 0] + bundle["switch"], a, 0)
    return a, p.max(-1) < bundle["threshold"]


def choose(bundle, prior, image):
    v = infer(bundle["vision"], image)
    base = np.take_along_axis(v, np.asarray(prior)[..., None], axis=-1)[..., 0]
    return np.where(v.max(-1) > base + bundle["replace"], v.argmax(-1), prior)


def grade(y, indices, requested):
    marks = y[np.arange(len(y)), indices]
    return {
        "n": len(y),
        "ok": int(marks[:, 0].sum()),
        "all_three": int(marks[:, 0].reshape(-1, 3).min(1).sum()),
        "limits": int((1 - marks[:, 1]).sum()),
        "changes": int((indices != 0).sum()),
        "shots": int(requested.sum()),
    }


def fit(folder):
    train, cal = development(folder)
    bundle = models(train)
    y, x, rgb = cal["y"], cal["x"], cal["rgb"]
    good = np.isfinite(rgb).all(1)
    p = infer(bundle["touch"], x)
    q = np.full_like(p, -np.inf)
    q[good] = infer(bundle["vision"], rgb[good])
    margins = (0, 0.025, 0.05, 0.1, 0.2, 2.0)
    grid = []
    for m in margins:
        a = np.where(p.max(1) > p[:, 0] + m, p.argmax(1), 0)
        grid.append({"switch": m} | grade(y, a, np.zeros(len(y), bool)))

    def key(r):
        return -r["limits"], 50 * r["ok"] - r["shots"], r["all_three"], -r["changes"]

    best = max(grid, key=key)
    bundle["switch"] = best["switch"]
    a, _ = preferences(bundle | {"threshold": -2}, x)
    sweep = []
    for m in margins[:-1]:
        replace = good & (q.max(1) > q[np.arange(len(a)), a] + m)
        for t in (-2.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2.0):
            ask = p.max(1) < t
            ix = np.where(ask & replace, q.argmax(1), a)
            sweep.append({"replace": m, "threshold": t} | grade(y, ix, ask))
    plan = max(sweep, key=key)
    bundle.update(
        threshold=plan["threshold"],
        replace=plan["replace"],
        physical_counts=[len(train["seed"]), len(cal["seed"])],
        touch_grid=grid,
        vision_grid=sweep,
        validation={
            "primary": "all eligible regrips at unchanged velocity, paired success versus local and versus touch",
            "stress": "same controller reobserves each of three velocity interventions, report intersection per start",
            "splits": [6260000, 6262400, 6260480],
            "observation_ms": SEE,
            "choice_ms": ACT,
            "catch_shifts_ms": SHIFTS,
        },
    )
    raw = json.dumps(bundle, separators=(",", ":"), allow_nan=False) + "\n"
    file = folder / "catch.json"
    if file.is_file():
        assert file.read_text() == raw
    else:
        file.write_text(raw)
    print("touch", best, "camera", plan, "all", max(sweep, key=lambda v: v["ok"]))
    return bundle


@lru_cache
def policy(folder):
    return json.loads((folder / "catch.json").read_text())


class Intercept:
    def __init__(self, folder, seed, lag=ACT - SEE):
        self.model = policy(folder)
        self.seed = seed
        self.lag = lag
        self.asked = self.used = False
        self.x = self.frame = self.photo = None
        self.index = self.prior = 0

    def tick(self, s, t, d):
        delta = t - s.launch
        if delta == SEE:
            self.x = local(s.pad, s.encoder, s.launch)
            a, ask = preferences(self.model, self.x)
            self.prior, self.asked = int(a), bool(ask)
            if self.asked:
                self.photo = visual(d.qpos.copy(), self.seed + 15000000)
        if delta == ACT:
            self.index = self.prior
            if self.asked and self.lag <= ACT - SEE and self.photo[0] is not None:
                self.frame = frame(self.photo)
                self.used = True
                self.index = int(choose(self.model, self.prior, self.frame))
            # Keep the previously committed prefix and the end of the hold.
            cmd = retime(s.commands[: s.launch + 1040], s.launch, SHIFTS[self.index])
            s.install(cmd, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    fit(p.parse_args().folder)
