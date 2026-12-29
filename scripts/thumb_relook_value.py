"""Does the reason for acquiring an image change which trials benefit?

The time cue, camera, regrip, strike library, and motor estimators are shared.
Use paired practice branches to learn the change in task completion.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_cue import Cue, collect, load, samples
from thumb_relook_data import branch, pool
from thumb_relook_early import snapshot
from thumb_relook_fresh import cases

POLICIES = ("cue_blind", "early_motor", "value_motor")


def selected():
    return [c for c in cases() if branch(c)]


def feature(c):
    _, x, ready = snapshot(c, quantized=True)
    return x, ready


def observe(folder, n):
    data = [c for c in samples() if c[3] != 4]
    with pool(n) as w:
        x, ready = zip(*w.map(feature, data, chunksize=4), strict=True)
    np.savez_compressed(
        folder / "value_inputs.npz",
        x=x,
        ready=ready,
        seed=[c[0] for c in data],
        sub=[c[3] for c in data],
    )


def fit(folder):
    with np.load(folder / "value_inputs.npz") as v:
        seed, sub, x, ready = (v[k] for k in ("seed", "sub", "x", "ready"))
    a, b = [
        [
            r
            for r in rows(folder, source + "_rust.csv")
            if r["policy"] == m and r["sub"] != "4"
        ]
        for source, m in (("cue", "cue_blind"), ("motor", "early_motor"))
    ]
    prob = infer(load(folder)["contact"], x)[:, 0]
    valid = []
    for i, (r, s) in enumerate(zip(a, b, strict=True)):
        assert (r["seed"], r["sub"], r["risk"]) == (s["seed"], s["sub"], s["risk"])
        assert (int(r["seed"]), int(r["sub"])) == (seed[i], sub[i])
        can = bool(r["risk"])
        valid.append(can)
        if can:
            assert (
                ready[i]
                and round(float(prob[i]), 6) == float(r["risk"])
                and s["stamp"] == "18"
            )
        else:
            assert s["stamp"] == "0" and r["ok"] == s["ok"]
    assert len(seed) == len(a) == len(b)
    valid = np.array(valid)
    train = valid & (seed < 6250900)
    cal = valid & (seed >= 6250900)

    def labels(group):
        return np.array(
            [
                [int(r["ok"]), int(r["restored"] == "0"), int(r["safe"] == "0")]
                for r in group
            ]
        )

    before, after = map(labels, (a, b))
    change = (after - before) @ [1.0, -1.0, -1.0]
    model = forest(x[train], change[train], trees=32, depth=5, leaf=12)
    p = infer(model, x[cal])[:, 0]
    grid = []
    for t in (-5, *np.quantile(p, np.arange(1, 20) / 20), 5):
        take = p > t
        success, bad, limit = map(
            int, np.where(take[:, None], after[cal], before[cal]).sum(0)
        )
        grid.append(
            {
                "threshold": float(t),
                "frames": int(take.sum()),
                "success": success,
                "invalid": bad,
                "limits": limit,
                "n": len(p),
                "objective": int(50 * (success - bad - limit) - take.sum()),
            }
        )
    answer = max(grid, key=lambda a: (a["objective"], -a["frames"]))
    record = {
        "training": int(train.sum()),
        "grid": grid,
        "gate": answer,
        "model": model,
        "protocol": "Before intervention, predicted delay > 89 ms, all starts including veto. Same cue and seven actions. Compare to no image and always attempt at +18.",
        "assessment_seeds": [6260000, 6262400, 6260480],
    }
    text = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
    path = folder / "value.json"
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    print("cal", grid[-1], answer, grid[0])
    return record


@lru_cache
def policy(folder):
    return json.loads((folder / "value.json").read_text())


class ValueCue(Cue):
    def __init__(self, folder):
        super().__init__(load(folder), "cue_blind")
        self.value = policy(folder)

    def assess(self, x):
        p, again, _ = super().assess(x)
        gain = float(infer(self.value["model"], x)[0])
        return p, again, gain > self.value["gate"]["threshold"]


def summarize(folder):
    data = rows(folder, "value_rust.csv")
    groups = {k: [] for k in ("1", "2", "4")}
    for (c, mode), r in zip(
        ((c, m) for c in selected() for m in POLICIES), data, strict=True
    ):
        assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (c[0], c[3], mode)
        assert r["hold"] == "1" and r["first"] == "0" and int(r["reply"]) == 170 + c[4]
        assert r["stamp"] in ("0", "18") and int(r["used"]) == (r["stamp"] == "18")
        assert (r["status"] == "launched") == (r["outcome"] != "unknown")
        if r["status"] == "launched":
            assert int(r["writes"]) == int(r["launch"]) + 1040 <= 2000
            passed = all(
                r[k] == "1"
                for k in ("clamped", "restored", "turn", "solo", "stable", "safe")
            )
            passed = passed and (r["regrip"] == "0" or r["again"] == "1")
            assert (r["outcome"] == "success") == passed
        assert int(r["ok"]) == (r["outcome"] == "success")
        groups[r["sub"]].append(r)
    for sub, out in groups.items():
        a, b, c = [out[j::3] for j in range(3)]
        for i, j, k in zip(a, b, c, strict=True):
            assert i["stamp"] == "0" and i["risk"] == j["risk"] == k["risk"]
            assert (j["stamp"] != "0") == bool(j["risk"])
            ref = j if k["used"] == "1" else i
            assert all(ref[t] == k[t] for t in k if t != "policy")
        for m, r in zip(POLICIES, (a, b, c), strict=True):
            success = [int(s["ok"]) for s in r]
            stat = {
                "sub": sub,
                "policy": m,
                "n": len(r),
                "ok": sum(success),
                "frames": sum(int(s["used"]) for s in r),
                "grips": sum(int(s["regrip"]) for s in r),
                "unknown": sum(s["outcome"] == "unknown" for s in r),
                "invalid": sum(s["restored"] == "0" for s in r),
                "limits": sum(s["safe"] == "0" for s in r),
            }
            for label, g in (("blind", a), ("always", b)):
                w, l, p = difference(success, [int(s["ok"]) for s in g])
                stat.update({label + "_gain": w, label + "_loss": l, label + "_p": p})
            yield stat


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--signals", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.signals:
        observe(args.folder, args.jobs)
    if args.fit:
        fit(args.folder)
    if args.run:
        collect(args.folder, args.jobs, "value", POLICIES, selected())
    if args.run or not (args.signals or args.fit):
        write_csv(args.folder / "value.csv", list(summarize(args.folder)))
