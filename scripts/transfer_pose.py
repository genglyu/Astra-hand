"""Change observation poses, never image acceptance tests, for the low camera."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from transfer_trials import FILE as BASE
from transfer_trials import cases, direct

FILE = OUT / "transfer_pose.json"
TUNE = ("scanpick", "nailpick", "edgepick")


def settings(task):
    # Move the start perpendicular to the scan baseline. For the bare hand
    # correct the push length after seeing the initial edge distance.
    return (
        {"slide_gain": 0.65} if task == "edgepick" else {"view_shift_mm": [-9.0, -9.0]}
    )


def jobs():
    for task, name, opts in cases():
        if task in TUNE:
            yield {
                "task": task,
                "name": name,
                "options": opts,
                "policy": settings(task),
                "source": "matched",
            }
    rng = np.random.default_rng(281079)
    for task in TUNE:
        for i in range(20):
            theta = rng.uniform(-np.pi, np.pi)
            radius = rng.uniform(0.45, 1.0)
            shift = radius * np.r_[np.cos(theta), np.sin(theta)]
            opts = {"spin": float(rng.uniform(0, 7.5))}
            if task == "edgepick":
                opts.update(offset=(shift * [1.6, 3.6]).tolist(), force=0.94)
            else:
                opts["shift"] = (shift * 6.0).tolist()
                if task == "scanpick":
                    opts.update(scan=True, surface_mm=float(rng.uniform(-3.0, 3.0)))
            yield {
                "task": task,
                "name": "extra_" + str(i),
                "options": opts,
                "policy": settings(task),
                "source": "extra",
            }


def run(data):
    r = direct(data["task"], data["options"] | data["policy"], "low")
    if data["source"] == "extra":
        r["unchanged"] = direct(data["task"], data["options"], "low")
    print(data["task"], data["name"], r["passed"], r.get("reason", ""), flush=True)
    return {**data, **r}


def summary(rows):
    out = {}
    base = {
        (r["task"], r["name"]): r
        for r in json.loads(BASE.read_text())["trials"]
        if r["mount"] == "low"
    }
    for row, req in zip(rows, jobs(), strict=True):
        assert {k: row[k] for k in req} == req
        task = row["task"]
        if row["source"] == "matched":
            before = base[(task, row["name"])]
            assert row["options"] == before["options"]
        else:
            before = row["unchanged"]
        stats = out.setdefault(row["source"], {}).setdefault(
            task,
            {"n": 0, "before": 0, "after": 0, "restored": 0, "lost": 0, "refused": 0},
        )
        stats["n"] += 1
        for item in (row, before):
            if not item["refused"]:
                assert item["passed"] == (item["action_passed"] and item["actuators"])
        stats["before"] += before["passed"]
        stats["after"] += row["passed"]
        stats["restored"] += row["passed"] and not before["passed"]
        stats["lost"] += before["passed"] and not row["passed"]
        stats["refused"] += row["refused"]
    return out


def record(workers=5, check=False):
    if check:
        doc = json.loads(FILE.read_text())
        assert doc["summary"] == summary(doc["trials"])
    else:
        tmp = FILE.with_suffix(".part.jsonl")
        with ProcessPoolExecutor(workers) as pool, tmp.open("w") as stream:
            rows = []
            for row in pool.map(run, jobs(), buffersize=2 * workers):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
        doc = {"origin": "simulation", "trials": rows, "summary": summary(rows)}
        FILE.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        tmp.unlink()
    print(doc["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    record(**vars(p.parse_args()))
