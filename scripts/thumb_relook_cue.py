"""Who really needs the camera when the upper layer only gives a release cue?"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_data import branch, cases, pool
from thumb_relook_fit import archive, value
from thumb_relook_rust import CUE, execute

METHODS = ("local", *CUE)


def samples():
    # Freeze eligibility before any trajectory. Never filter out a later grip veto.
    return [
        c
        for sub in (1, 2, 4)
        for c in cases("cue", sub)
        if branch(c) and (sub != 4 or c[0] < 6250300)
    ]


def inputs(d):
    take = d["available"]
    x = d["early"][take]
    return x, np.c_[x, d["urgent"][take]], 1 - d["y"][take, 0, 1]


def fit(folder):
    tr = archive(folder, "train")
    cal = archive(folder, "cal")
    u, v, bad = inputs(tr)
    m = {
        "contact": forest(u, bad, trees=12, depth=5, leaf=6),
        "image": forest(v, bad, trees=12, depth=5, leaf=6),
    }
    # Indices 1..7 overwrite the whole flick correction, so none depends
    # on the reviewer's original answer. No thumb pulse, first image or advice.
    for name, x, y, i in [
        (
            "ordinary",
            tr["x"],
            tr["y"],
            tr["flags"][:, 2].astype(bool) & tr["available"],
        ),
        ("recovered", tr["after"], tr["regrasp"], tr["after_free"].astype(bool)),
    ]:
        m[name] = forest(x[i], value(y[i, 1:8]), trees=12, depth=7, leaf=6)
    u, v, bad = inputs(cal)
    a = infer(m["contact"], u)[:, 0]
    b = infer(m["image"], v)[:, 0]

    def score(again, frames):
        miss = int(sum(~again & (bad == 1)))
        extra = int(sum(again & (bad == 0)))
        return {
            "miss": miss,
            "extra": extra,
            "shots": frames,
            "loss": 4 * miss + extra + 0.02 * frames,
        }

    def key(item):
        return item["loss"], item["miss"], item["shots"]

    levels = [
        0.01,
        0.03,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95,
    ]

    def threshold(p):
        return min(
            (score(p > t, 0) | {"cutoff": t} for t in levels),
            key=lambda r: (*key(r), abs(r["cutoff"] - 0.5)),
        )

    cut = threshold(a)
    check = threshold(b)
    grid = []
    for lo in [-1, *levels]:
        for hi in [*levels, 2]:
            if lo <= cut["cutoff"] <= hi:
                look = (lo < a) & (a <= hi)
                accept = np.where(look, b > check["cutoff"], a > cut["cutoff"])
                grid.append(score(accept, int(look.sum())) | {"low": lo, "high": hi})
    g = min(grid, key=key)
    m.update(
        contact_threshold=cut["cutoff"],
        image_threshold=check["cutoff"],
        low=g["low"],
        high=g["high"],
    )
    setup = {
        "calibration": {
            "eligible": len(bad),
            "bad": int(sum(bad)),
            "cue_blind": cut,
            "cue_all": check
            | {"shots": len(bad), "loss": check["loss"] + 0.02 * len(bad)},
            "cue_ask": g,
        },
        "seeds": [6250000, 6251200],
        "fine_stop": 6250300,
        "preselect": "eta > 89",
        "compare": "cue_ask vs cue_blind, invalid launches, completion, acquired frames, all selected starts",
        "methods": METHODS,
        "model": m,
    }
    print(setup["calibration"], flush=True)
    raw = json.dumps(setup, separators=(",", ":"), allow_nan=False) + "\n"
    path = folder / "cue.json"
    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)
    return m


@lru_cache
def load(folder):
    return json.loads((folder / "cue.json").read_text())["model"]


class Cue:
    def __init__(self, model, mode):
        if mode not in CUE:
            raise ValueError(mode)
        self.model = model
        self.mode = mode

    def assess(self, x):
        p = float(infer(self.model["contact"], x)[0])
        query = self.mode == "cue_all" or (
            self.mode == "cue_ask" and self.model["low"] < p <= self.model["high"]
        )
        return p, p > self.model["contact_threshold"], query

    def resolve(self, x, img):
        p = infer(self.model["image"], np.r_[x, img])[0]
        return bool(p > self.model["image_threshold"])

    def flick(self, x, again):
        values = infer(self.model["recovered" if again else "ordinary"], x)
        return 1 + int(values.argmax())


def run(job):
    folder, c, methods = job
    return [execute((folder, c, m)) for m in methods]


def collect(folder, n, name="cue", methods=METHODS, data=None):
    path = folder / (name + "_rust.csv")
    if data is None:
        data = samples()
    if path.exists():
        done = rows(folder, path.name)
        assert len(done) % len(methods) == 0
        for i, r in enumerate(done):
            c = data[i // len(methods)]
            assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (
                c[0],
                c[3],
                methods[i % len(methods)],
            )
        data = data[len(done) // len(methods) :]
    with pool(n) as workers, path.open("a") as f:
        writer = None
        todo = ((folder, c, methods) for c in data)
        for i, group in enumerate(workers.map(run, todo, buffersize=2 * n)):
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=group[0].keys(), lineterminator="\n"
                )
                if not f.tell():
                    writer.writeheader()
            writer.writerows(group)
            f.flush()
            if i % 50 == 0:
                print(name, i, flush=True)


def summarize(folder):
    data = rows(folder, "cue_rust.csv")
    for (c, m), r in zip(
        ((c, m) for c in samples() for m in METHODS), data, strict=True
    ):
        assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (c[0], c[3], m)
        assert r["hold"] == "1" and int(r["reply"]) == 170 + c[4]
        if m in CUE:
            assert r["first"] == "0" and r["stamp"] in ("0", "18")
            assert r["used"] == str(int(r["stamp"] == "18"))
            if m == "cue_blind":
                assert r["stamp"] == "0"
            if m == "cue_all" and r["risk"]:
                assert r["stamp"] == "18"
            assert 0 <= int(r["action"]) <= 7
        if r["status"] != "launched":
            assert r["outcome"] == "unknown" and r["ok"] == "0"
        else:
            assert int(r["writes"]) == int(r["launch"]) + 1040 <= 2000
            ok = all(
                r[k] == "1"
                for k in ("clamped", "turn", "solo", "stable", "safe", "restored")
            )
            ok = ok and (r["regrip"] == "0" or r["again"] == "1")
            assert r["outcome"] == ("success" if ok else "failure")
            assert int(r["ok"]) == int(ok)
    for sub in ("1", "2", "4"):
        group = {
            k: [r for r in data if r["sub"] == sub and r["policy"] == k]
            for k in METHODS
        }
        # Same information and same motors must give exactly the same trajectory.
        for r, b, v in zip(
            *(group[k] for k in ("cue_ask", "cue_blind", "cue_all")), strict=True
        ):
            same = v if r["used"] == "1" else b
            assert all(r[k] == same[k] for k in r if k != "policy")
        for mode, z in group.items():
            stats = {
                "sub": sub,
                "policy": mode,
                "n": len(z),
                "frames": sum(int(r["first"]) + int(r["stamp"] != "0") for r in z),
                "ok": sum(int(r["ok"]) for r in z),
                "invalid": sum(r["restored"] == "0" for r in z),
                "unknown": sum(r["outcome"] == "unknown" for r in z),
                "limits": sum(r["safe"] == "0" for r in z),
                "grips": sum(int(r["regrip"]) for r in z),
                "restored_grips": sum(r["again"] == r["restored"] == "1" for r in z),
                "changed_grips": sum(
                    r["regrip"] != b["regrip"]
                    for r, b in zip(z, group["cue_blind"], strict=True)
                ),
            }
            for k in ("local", "cue_blind", "cue_all"):
                stats[k + "_gain"], stats[k + "_loss"], stats[k + "_p"] = difference(
                    [int(r["ok"]) for r in z], [int(r["ok"]) for r in group[k]]
                )
            yield stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.fit:
        fit(args.folder)
    if args.run:
        collect(args.folder, args.jobs)
    if args.run or not args.fit:
        write_csv(args.folder / "cue.csv", list(summarize(args.folder)))
