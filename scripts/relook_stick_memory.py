"""Can a remembered correction replace the second view of the chopsticks?"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from relook_compare import write_csv
from relook_policy import forest, infer, read
from relook_sticks import cases, execute, prefix
from scipy.stats import binomtest

SPLITS = {"practice": (6414000, 128), "exam": (6415000, 256)}
BRANCHES = ("prior", "mean", "fingers", "camera")


def teach(folder):
    # One teaching signal per practice grasp. Even failed transfers are retained.
    samples = read(folder, "sticks", "train")
    x = np.array([r["local"] for r in samples])
    offsets = np.array([r["branches"]["1"]["step_mm_deg"] for r in samples])
    tree = forest(x, offsets, trees=32, depth=7, leaf=4)
    return {
        "correction": tree,
        "mean": offsets.mean(0).tolist(),
        "spread": offsets.std(0).tolist(),
        "center": x.mean(0).tolist(),
        "scale": np.maximum(x.std(0), 0.1).tolist(),
    }


def predict(m, x):
    tree = m["correction"]
    # Each tree uses only the same 8 joint snapshots from the temporary pinch.
    out = np.array(
        [infer({"width": tree["width"], "forest": [t]}, x) for t in tree["forest"]]
    )
    std = np.linalg.norm(out.std(0) / m["spread"])
    distance = np.abs((np.asarray(x) - m["center"]) / m["scale"])
    return out.mean(0), [
        float(std),
        float(np.sqrt(np.mean(distance**2))),
        float(distance.max()),
    ]


def scenarios(split):
    seed, count = SPLITS[split]
    for c in cases(count, seed):
        if c["id"] % 2:
            c["sticks_mm_deg"] = (np.asarray(c["sticks_mm_deg"]) * 2).tolist()
        yield c, seed + c["id"]


def decide(gate, readings):
    return (
        "camera" if readings[gate["feature"]] > gate["threshold"] else gate["default"]
    )


def run(job):
    case, seed, m, gate = job
    e, legs, st, x, status = prefix(case, seed)
    y, u = predict(m, x)
    offsets = {"prior": None, "mean": np.array(m["mean"]), "fingers": y, "camera": None}
    choices = BRANCHES if gate is None else (decide(gate, u),)
    out = {}
    for name in choices:
        if status != "eligible":
            out[name] = {"passed": False, "stop": status, "seen": False}
            continue
        out[name] = execute(
            e, legs.copy(), copy(st), case, name == "camera", offset=offsets[name]
        )
    return {
        "index": case["id"],
        "seed": seed,
        "status": status,
        "u": u,
        "branches": out,
    }


def read_rows(folder, split, *, partial=False):
    name = "exam" if split == "live" else split
    file = folder / f"stick_memory_{split}.jsonl"
    rows = (
        [json.loads(s) for s in file.read_text().splitlines()] if file.exists() else []
    )
    start, n = SPLITS[name]
    assert len(rows) <= n if partial else len(rows) == n
    for i, row in enumerate(rows):
        assert (row["index"], row["seed"]) == (i, start + i)
        if split != "live":
            assert tuple(row["branches"]) == BRANCHES
    return rows


def collect(folder, pool, split, m, gate=None):
    jobs = [(c, s, m, gate) for c, s in scenarios("exam" if split == "live" else split)]
    done = len(read_rows(folder, split, partial=True))
    with (folder / f"stick_memory_{split}.jsonl").open("a") as f:
        for r in pool.map(run, jobs[done:]):
            print(
                json.dumps(r, separators=(",", ":"), allow_nan=False),
                file=f,
                flush=True,
            )
            if r["index"] % 10 == 0:
                print(split, r["index"], flush=True)


def score(rows, names):
    choices = [r["branches"][k] for r, k in zip(rows, names, strict=True)]
    return {
        "n": len(rows),
        "ok": sum(b["passed"] for b in choices),
        "attempts": sum(
            k == "camera" and r["status"] == "eligible"
            for k, r in zip(names, rows, strict=True)
        ),
        "used": sum(b["seen"] for b in choices),
        "block": sum(
            b.get("stop", "done") in ("block_view", "transfer", "done") for b in choices
        ),
        "limits": sum(
            b.get("stop") == "initial_contact" or not b.get("physical_limits_ok", True)
            for b in choices
        ),
        "uncertain": sum(
            b.get("stop") in ("first_grasp", "pickup", "toss", "turn") for b in choices
        ),
    }


def calibrate(rows):
    # Preserve successful completions before minimizing constraint errors and camera use.
    candidates = []
    for default in BRANCHES[:-1]:
        for i, feature in enumerate(np.array([r["u"] for r in rows]).T):
            for t in [-1, *np.quantile(feature, np.arange(1, 10) / 10), 1e9]:
                gate = {"default": default, "feature": i, "threshold": float(t)}
                choices = [decide(gate, r["u"]) for r in rows]
                candidates.append(gate | score(rows, choices))
    return max(
        candidates,
        key=lambda s: (s["ok"], -s["limits"], -s["uncertain"], -s["attempts"]),
    )


def report(folder, gate):
    test = read_rows(folder, "exam")
    live = read_rows(folder, "live")
    for a, b in zip(test, live, strict=True):
        key = decide(gate, a["u"])
        assert b == a | {"branches": {key: a["branches"][key]}}
    table = []
    for group, rows in (("all", test), ("nominal", test[::2]), ("double", test[1::2])):
        for method in (*BRANCHES, "policy"):
            names = [
                decide(gate, r["u"]) if method == "policy" else method for r in rows
            ]
            row = {"group": group, "method": method, **score(rows, names)}
            for other in ("prior", "mean", "camera"):
                diff = [
                    int(r["branches"][k]["passed"])
                    - int(r["branches"][other]["passed"])
                    for r, k in zip(rows, names, strict=True)
                ]
                w, losses = diff.count(1), diff.count(-1)
                row[other + "_gain"] = w
                row[other + "_loss"] = losses
                row[other + "_p"] = (
                    float(f"{binomtest(w, w + losses).pvalue:.7g}")
                    if w + losses
                    else 1.0
                )
            table.append(row)
    write_csv(folder / "stick_memory.csv", table)
    return table


def main(folder, n):
    m = teach(folder)
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
        collect(folder, pool, "practice", m)
        gate = calibrate(read_rows(folder, "practice"))
        print(gate, flush=True)
        path = folder / "stick_memory.json"
        frozen = (
            json.dumps(
                {"model": m, "gate": gate, "seeds": SPLITS},
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        if path.exists():
            assert path.read_text() == frozen
        else:
            path.write_text(frozen)
        collect(folder, pool, "exam", m)
        collect(folder, pool, "live", m, gate)
    report(folder, gate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    main(a.folder, a.jobs)
