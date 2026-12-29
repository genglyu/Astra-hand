"""Freeze the separate task denominators. Verify the one-branch live replays."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from relook_policy import TASKS, read, select
from scipy.stats import binomtest


def write_csv(path, rows):
    with path.open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(pairs, names):
    current = pairs["policy"]
    out = {}
    for name in names:
        delta = [
            r["passed"] - b["passed"] for r, b in zip(current, pairs[name], strict=True)
        ]
        w, l = delta.count(1), delta.count(-1)
        out[name + "_gain"] = w
        out[name + "_loss"] = l
        out[name + "_p"] = float(f"{binomtest(w, w + l).pvalue:.7g}") if w + l else 1.0
    return out


def verify(kind, src, live, decision):
    assert src["local"] == live["local"]
    j = str(decision["action"])
    assert live["branches"] == {j: src["branches"][j]}, (kind, decision)
    if kind == "sticks":
        assert src["status"] == live["status"] and src["id"] == live["id"]
    else:
        assert src["setting"] == live["setting"] and src["seed"] == live["seed"]
        assert int(live["look"]) == decision["look"]
        assert (live["first"] is not None) == bool(decision["other_frame"])
        if live["first"] is not None:
            assert live["first"] == src["first"]
        assert live["image"] == (src["image"] if decision["look"] else None)


def report(folder):
    totals = []
    choices = []
    effects = []
    for kind in TASKS:
        src = read(folder, kind, "test")
        live = read(folder, kind, "live")
        model = json.loads((folder / f"{kind}_policy.json").read_text())
        assert model["task"] == kind
        pairs = {}
        for m in ("base", "fixed", "local", "always", "policy"):
            pairs[m] = [select(model, r, m) for r in src]
        for r, l, a in zip(src, live, pairs["policy"], strict=True):
            verify(kind, r, l, a)
            choices.append(a)
        for setting in ["all"] if kind == "sticks" else ["all", "nominal", "shift"]:
            subset = {
                k: [r for r in v if setting == "all" or r["setting"] == setting]
                for k, v in pairs.items()
            }
            effects.append(
                dict(
                    task=kind,
                    setting=setting,
                    n=len(subset["base"]),
                    **compare(subset, ("base", "local", "always")),
                )
            )
            for method, rows in subset.items():
                total = {
                    "task": kind,
                    "setting": setting,
                    "method": method,
                    "n": len(rows),
                }
                for k in (
                    "passed",
                    "other_frame",
                    "look",
                    "used",
                    "violation",
                    "limits_unknown",
                ):
                    total[k] = sum(r[k] for r in rows)
                for k in ("ms", "work"):
                    total["mean_" + k] = (
                        round(np.mean([r[k] for r in rows]), 5)
                        if kind != "sticks"
                        else ""
                    )
                total["actions"] = json.dumps(
                    dict(sorted(Counter(r["action"] for r in rows).items()))
                )
                totals.append(total)
        print(kind, len(src), "live replays matched", flush=True)
    write_csv(folder / "summary.csv", totals)
    write_csv(folder / "decisions.csv", choices)
    write_csv(folder / "paired.csv", effects)
    return totals, effects


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
