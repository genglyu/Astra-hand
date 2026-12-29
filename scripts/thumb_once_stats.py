"""Audit pairs, refit no parameters, and compare the same actions used without vision."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from thumb_once import choose, load
from thumb_trials import trial


def read(out):
    data = defaultdict(dict)
    with (out / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            spec = r["group"], int(r["substeps"]), int(r["seed"])
            assert r["policy"] not in data[spec]
            data[spec][r["policy"]] = r
    return data


def audit(data, pilot):
    actions, rules = load(pilot=pilot)
    for (g, s, k), arms in data.items():
        assert set(arms) == set(rules) | {"shuffled"}
        for arm, r in arms.items():
            assert int(r["passed"]) == all(
                int(r[n]) for n in ("turn", "solo", "stable", "safe")
            )
            assert int(r["frames"]) == int(arm not in ("A", "fixed"))
            if r["frames"] == "1":
                src = int(r["source_seed"])
                assert (arm == "shuffled" and g != "still") == (src != k)
                ref = data[g, s, src]["C"]
                keys = ["cx", "cy", "axis_deg", "scale_px"]
                assert all(r[name] == ref[name] for name in keys)
                x = [float(r[name]) for name in keys] if r["cx"] else None
                assert choose(rules["C" if arm == "shuffled" else arm], x) == int(
                    r["action"]
                )
            else:
                assert int(r["action"]) == rules[arm]
            assert int(r["action"]) < len(actions)


def fixed(spec):
    g, k, grip = spec
    return trial(("refined", g, k, 1, -1), grip=grip)["passed"]


def blind(out, data, jobs, pilot):
    actions, rules = load(pilot=pilot)

    # Replay missing counterfactuals. Even a policy selecting one constant per
    # disturbance type can be compared to the image-conditioned rule.
    def leaves(rule):
        if isinstance(rule, int):
            return {rule}
        return leaves(rule["left"]) | leaves(rule["right"])

    ids = sorted(leaves(rules["C"]) | {0})
    table = {}
    missing = {}
    for (g, s, k), arms in data.items():
        if s != 1 or g == "still":
            continue
        values = {int(r["action"]): int(r["passed"]) for r in arms.values()}
        for a in ids:
            key = g, k, a
            if a in values:
                table[key] = values[a]
            else:
                missing[key] = (g, k, actions[a])
    with ProcessPoolExecutor(jobs) as pool:
        table.update(zip(missing, pool.map(fixed, missing.values()), strict=True))
    with (out / "blind.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "seed", *[f"action_{a}" for a in ids]])
        for g, s, k in data:
            if s == 1 and g != "still":
                w.writerow([g, k, *[table[g, k, a] for a in ids]])


def sensitivity(out, data, pilot=False):
    """Offline pixel bias stress test. Reuse every measured case/action outcome."""
    _, rules = load(pilot=pilot)
    counts = defaultdict(int)
    with (out / "blind.csv").open() as f:
        for row in csv.DictReader(f):
            group = row["group"]
            obs = data[group, 1, int(row["seed"])]["C"]
            for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                x = None
                if obs["cx"]:
                    x = np.array(
                        [float(obs[k]) for k in ["cx", "cy", "axis_deg", "scale_px"]]
                    )
                    x[:2] += [dx, dy]
                a = choose(rules["C"], x)
                result = int(row[f"action_{a}"])
                if dx == dy == 0:
                    assert result == int(obs["passed"])
                counts[group, dx, dy] += result
    with (out / "bias.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "dx", "dy", "passed"])
        w.writerows([*key, val] for key, val in counts.items())


def stats(out, data):
    pairs = defaultdict(list)
    for (g, s, _), arms in data.items():
        if g != "still":
            for other in ("A", "fixed", "timing"):
                pairs[g, s, other].append(
                    (int(arms["C"]["passed"]), int(arms[other]["passed"]))
                )
    rows = []
    for (g, s, other), values in pairs.items():
        c, b = np.array(values).T
        win = int(sum(c > b))
        loss = int(sum(c < b))
        p = binomtest(win, win + loss).pvalue if win + loss else 1.0
        rows.append(
            {
                "group": g,
                "substeps": s,
                "control": other,
                "n": len(b),
                "C": c.sum(),
                "control_pass": b.sum(),
                "gain": win,
                "regression": loss,
                "p": p,
            }
        )
    prev = 0.0
    for i, r in enumerate(sorted(rows, key=lambda row: row["p"])):
        prev = max(prev, min(1.0, r["p"] * (len(rows) - i)))
        r["p_holm"] = prev
    with (out / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    data = read(args.out)
    audit(data, args.pilot)
    stats(args.out, data)
    blind(args.out, data, args.jobs, args.pilot)
    sensitivity(args.out, data, args.pilot)
