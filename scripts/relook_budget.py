"""Change task-level preferences while preserving the hand's learned motion scores."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from relook_compare import compare, verify, write_csv
from relook_policy import read, select
from relook_rotation import build, cases, collect, run

PREFERENCES = {"success": None, "plus20": 0.20, "plus05": 0.05}
PRICES = (0, 0.01, 0.025, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def train(folder):
    model = json.loads((folder / "ball_policy.json").read_text())
    if model["threshold"] != 2.0:
        raise ValueError("requires the frozen encoder-only ball skill")
    tr, ca = (read(folder, "ball", s) for s in ("train", "cal"))
    work = np.mean([[b["work"] for b in r["branches"].values()] for r in tr], axis=0)
    mean = np.mean([r["branches"]["0"]["work"] for r in ca])
    scores = []
    policy = model | {"work_mean": work.tolist()}
    for c in PRICES:
        rows = [select(policy | {"work_cost": c}, r, "policy") for r in ca]
        scores.append(
            {
                "price": c,
                "ok": sum(r["passed"] for r in rows),
                "joules": float(np.mean([r["work"] for r in rows])),
            }
        )
    prices = {"success": 0.0}
    for name, extra in PREFERENCES.items():
        if extra is None:
            continue
        options = [a for a in scores if a["joules"] <= (1 + extra) * mean]
        prices[name] = max(options, key=lambda a: (a["ok"], -a["joules"]))["price"]
    config = {
        "work_mean": work.tolist(),
        "reference": mean,
        "calibration": scores,
        "prices": prices,
    }
    (folder / "preferences.json").write_text(json.dumps(config, indent=2) + "\n")
    return {key: policy | {"work_cost": c} for key, c in prices.items()}


def confirm(folder, n, models):
    build()
    collect(folder, ("ball",), ("budget",), n, False)
    raw = read(folder, "ball", "budget")
    # Replay each delegated local preference with only the chosen action,
    # from a new initial state and with no camera.
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as w:
        for key, m in models.items():
            path = folder / f"ball_budget_{key}.jsonl"
            jobs = [(case, m) for case in cases("ball", "budget")]
            with path.open("w") as out:
                for l, r in zip(w.map(run, jobs), raw, strict=True):
                    verify("ball", r, l, select(m, r, "policy"))
                    print(
                        json.dumps(l, separators=(",", ":"), allow_nan=False), file=out
                    )
            print(key, len(raw), flush=True)


def report(folder, models):
    data = read(folder, "ball", "budget")
    table = {"base": [select(models["success"], r, "base") for r in data]}
    for key, m in models.items():
        table[key] = [select(m, r, "policy") for r in data]
        path = folder / f"ball_budget_{key}.jsonl"
        for r, line, d in zip(
            data, path.read_text().splitlines(), table[key], strict=True
        ):
            verify("ball", r, json.loads(line), d)
    result = []
    for k, rows in table.items():
        w = np.array([a["work"] for a in rows])
        result.append(
            dict(
                name=k,
                n=len(rows),
                passed=sum(a["passed"] for a in rows),
                work=round(w.mean(), 6),
                max_work=round(w.max(), 6),
                change_pct=round(
                    100 * (w.mean() / np.mean([a["work"] for a in table["base"]]) - 1),
                    3,
                ),
                changed=sum(r["action"] != 0 for r in rows),
                violations=sum(r["violation"] for r in rows),
                **compare(table | {"policy": rows}, ("base", "success")),
            )
        )
    write_csv(folder / "preferences.csv", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    models = train(a.folder)
    if a.confirm:
        confirm(a.folder, a.jobs, models)
    print(report(a.folder, models))
