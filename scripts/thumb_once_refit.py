"""Rescore finalists on full 1.15 s trajectories with the actual task acceptance criteria."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thumb_once import choose, load
from thumb_once_search import cases, tree
from thumb_trials import trial


def score(args):
    (g, k, s), action = args
    return trial(("refined", g, k, s, -1), grip=action)["passed"]


def fit_final(out):
    actions, old = load(out / "thumb_once.json", pilot=True)
    hit = np.load(out / "full.npy")
    obs = np.load(out / "table.npz")["obs"]
    target = hit.astype(float)
    target[[i for i, case in enumerate(cases()) if case[0] == "still"]] *= 30
    ids = np.arange(len(obs))
    delta = actions - actions[0]
    timed = np.flatnonzero((np.delete(delta, [0, 1, 4, 12], axis=1) == 0).all(1))

    def remap(t):
        if type(t) == int:
            return int(timed[t])
        return {**t, "left": remap(t["left"]), "right": remap(t["right"])}

    rules = {
        "A": 0,
        "fixed": int(target.sum(0).argmax()),
        "timing": remap(tree(obs, target[:, timed], ids, 4)),
        "C": tree(obs, target, ids, 4),
    }
    for key, rule in {**rules, "prev": old["C"]}.items():
        ix = [choose(rule, x) for x in obs]
        print(
            key,
            hit[ids, ix].sum(),
            hit[ids, ix][[i for i, c in enumerate(cases()) if c[0] == "still"]],
            rule,
        )
    (out / "final.json").write_text(
        json.dumps(
            {"actions": actions.tolist(), "rules": old, "full_rules": rules}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()
    actions, _ = load(args.out / "thumb_once.json", pilot=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        scores = list(pool.map(score, ((c, a) for c in cases() for a in actions)))
    np.save(args.out / "full", np.array(scores).reshape(-1, len(actions)))
    fit_final(args.out)
