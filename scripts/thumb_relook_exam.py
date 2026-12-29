"""Independent confirmation after discovery. Learn when to spend the single extra frame on diagnosis."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_data import jobs, pool
from thumb_relook_fit import archive, risk_inputs
from thumb_relook_rust import REVISIONS, execute


def fit(folder):
    from sklearn.model_selection import GroupKFold

    data = archive(folder, "train")
    n = len(data["seed"])
    ix = np.flatnonzero(data["available"])
    target = 1 - data["y"][:, 0, 1]
    models = ("combined", "extra", "contact", "first")
    folds = []
    for count in (3, 5, 8):
        scores = []
        for kind in models:
            x = risk_inputs(data, kind)
            p = np.zeros(n)
            groups = GroupKFold(count, shuffle=True, random_state=722)
            for a, b in groups.split(ix, groups=data["seed"][ix]):
                a, b = ix[a], ix[b]
                est = forest(x[a], target[a], trees=12, depth=5, leaf=6)
                p[b] = infer(est, x[b]).ravel()
            scores.append(p)
        folds.append(np.column_stack([target, *scores])[ix[data["allowed"][ix]]])
    y, p, q, contact, first = np.vstack(folds).T
    sweep = []
    for rule in ("band", "add_warning", "disagreement"):
        for w in (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
            look = abs(p - 0.5) < w
            if rule == "add_warning":
                look = look & (p <= 0.5)
            if rule == "disagreement":
                look = look | ((contact > 0.5) != (first > 0.5))
            active = np.where(look, q, p) > 0.5
            miss = int(sum(~active & (y == 1)))
            false = int(sum(active & (y == 0)))
            # Blindly releasing a badly placed pen costs more than a redundant regrip.
            sweep.append(
                {
                    "rule": rule,
                    "width": w,
                    "miss": miss,
                    "extra": false,
                    "n": int(sum(look)),
                    "loss": 4 * miss + false + 0.02 * int(sum(look)),
                }
            )
    best = min(sweep, key=lambda a: (a["loss"], a["n"]))
    record = {
        "selected": best,
        "grid": sweep,
        "unit": "pooled training folds only",
        "planned_splits": {
            "confirm": [6240000, 2400, [1, 2]],
            "confirm_fine": [6240000, 480, [4]],
        },
        "modes": REVISIONS,
        "primary": "full vs local, signed complete success per matched seed, separated by substeps",
        "secondary": "diagnostic vs full, launched but not restored, completion, camera use and extra regrips",
    }
    (folder / "exam.json").write_text(json.dumps(record, indent=2) + "\n")
    print("selected", best, flush=True)
    return best


@lru_cache
def choice(folder):
    return json.loads((folder / "exam.json").read_text())["selected"]


def review(folder, model):
    params = choice(folder)

    def look(x, a, p):
        in_band = abs(p - 0.5) < params["width"]
        if params["rule"] == "disagreement":
            c = infer(model["risk"]["contact"], x)[0] > 0.5
            f = infer(model["risk"]["first"], a)[0] > 0.5
            return in_band or c != f
        return in_band and (params["rule"] == "band" or p <= 0.5)

    return look


def batch(job):
    folder, case = job
    return [execute((folder, case, m)) for m in REVISIONS]


def collect(folder, split, n):
    data = jobs(split)
    path = folder / (split + "_rust.csv")
    if path.exists():
        done = rows(folder, path.name)
        assert len(done) % len(REVISIONS) == 0
        for i, r in enumerate(done):
            case = data[i // len(REVISIONS)]
            assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (
                case[0],
                case[3],
                REVISIONS[i % len(REVISIONS)],
            )
        data = data[len(done) // len(REVISIONS) :]
    with pool(n) as workers, path.open("a") as f:
        writer = None
        for i, group in enumerate(workers.map(batch, [(folder, c) for c in data])):
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=group[0].keys(), lineterminator="\n"
                )
                if not f.tell():
                    writer.writeheader()
            writer.writerows(group)
            f.flush()
            if i % 100 == 0:
                print(split, i, flush=True)


def summarize(folder, split):
    data = rows(folder, split + "_rust.csv")
    cases = jobs(split)
    for (c, m), r in zip(((c, m) for c in cases for m in REVISIONS), data, strict=True):
        assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (c[0], c[3], m)
        assert int(r["used"]) == int(int(r["stamp"]) > 0)
        if r["status"] == "launched":
            assert int(r["writes"]) == int(r["launch"]) + 1040 <= 2000
            passed = (
                all(r[j] == "1" for j in ("turn", "solo", "stable", "safe", "restored"))
                and (r["hold"] == "0" or r["clamped"] == "1")
                and (r["regrip"] == "0" or r["again"] == "1")
            )
            assert r["outcome"] == ("success" if passed else "failure")
        else:
            assert r["outcome"] == "unknown"
        assert int(r["ok"]) == (r["outcome"] == "success")
    result = []
    for sub in sorted({c[3] for c in cases}):
        group = {
            m: [r for r in data if int(r["sub"]) == sub and r["policy"] == m]
            for m in REVISIONS
        }
        for m, v in group.items():
            ok = [int(r["ok"]) for r in v]
            summary = {
                "sub": sub,
                "policy": m,
                "n": len(v),
                "ok": sum(ok),
                "held": sum(a["hold"] == "1" for a in v),
                "first": sum(a["first"] == "1" for a in v),
                "extra": sum(a["stamp"] != "0" for a in v),
                "urgent": sum(a["stamp"] == "18" for a in v),
                "regrip": sum(a["regrip"] == "1" for a in v),
                "regrip_success": sum(a["regrip"] == "1" and a["ok"] == "1" for a in v),
                "unknown": sum(a["outcome"] == "unknown" for a in v),
                "invalid": sum(a["restored"] == "0" for a in v),
                "limits_failed": sum(a["safe"] == "0" for a in v),
                "writes": sum(int(a["writes"]) for a in v),
            }
            for tag in ("previous", "local", "full", "always_late"):
                r = [int(a["ok"]) for a in group[tag]]
                summary[tag + "_gain"], summary[tag + "_loss"], summary[tag + "_p"] = (
                    difference(ok, r)
                )
            result.append(summary)
        for a, b in zip(group["full"], group["diagnostic"], strict=True):
            if b["stamp"] != "18":
                assert all(a[k] == b[k] for k in a if k != "policy")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.fit:
        fit(a.folder)
    if not a.fit or a.run:
        output = []
        for k in ("confirm", "confirm_fine"):
            if a.run:
                collect(a.folder, k, a.jobs)
            output.extend(summarize(a.folder, k))
        write_csv(a.folder / "confirmation.csv", output)
