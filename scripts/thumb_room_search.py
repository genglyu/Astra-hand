"""Practice a preparation on old seeds, with paired probes of downstream actions."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_relook_data import pool
from thumb_room_motion import ZERO, valid
from thumb_room_sim import EFFECTS, HANDOFF, STEPS, Start, earlier

AMPS = np.array([18, 12, 16, 18, 18, 12, 5, 14, 12, 14, 16, 14, 16, 18, 16])
WINDOWS = ((0, 1, 3), (1, 2, 5), (0, 2, 4), (1, 3, 6))
GENERATIONS = 24
POPULATION = 12


def balanced(cases, per_step, seed):
    rng = np.random.default_rng(seed)
    indices = []
    for sub in (1, 2):
        same = [i for i, (c, _) in enumerate(cases) if c[3] == sub]
        indices.append(rng.permutation(same)[:per_step])
    return np.column_stack(indices).reshape(-1)


def probes():
    p = [ZERO]
    for i in range(15):
        for a in (-16, 16):
            x = tuple(np.eye(15)[i] * a)
            assert valid(x)
            p.append(x)
    return p


def roll(job):
    item, params, fingers = job
    start = Start(*item)
    h, g = [], []
    for param in params:
        handoff, _, grid = start.grid(param, fingers=fingers)
        h.append(handoff)
        g.append(grid)
    return h, g


def sample(folder, name, n, items, params, fingers):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".npz")
    keys = {
        "seeds": np.array([(c[0], c[3]) for c, r in items]),
        "params": np.array(params),
        "fingers": np.array(fingers),
        "offsets": STEPS,
        "keys": HANDOFF,
        "effects": EFFECTS,
    }
    if path.exists():
        with np.load(path) as z:
            for k, v in keys.items():
                np.testing.assert_array_equal(v, z[k])
            hand, grid = z["hand"], z["grid"]
    else:
        with pool(n) as w:
            data = []
            for j, y in enumerate(
                w.map(
                    roll, [(item, params, fingers) for item in items], buffersize=3 * n
                )
            ):
                data.append(y)
                print(name, j + 1, len(items), flush=True)
        hand, grid = map(np.array, zip(*data, strict=True))
        np.savez_compressed(path, **keys, hand=hand, grid=grid)
    assert grid.shape[:4] == (len(items), len(params), len(fingers), len(STEPS))
    return hand, grid


def pilot(folder, n):
    cases = earlier("practice")
    subset = [cases[i] for i in balanced(cases, 12, 403)]
    return sample(folder, "pilot", n, subset, probes(), [1, 3, 5])


def utility(h, g):
    """Each row is a start and each column a preparation, larger is better."""
    # Normalize the three geometric errors using the unchanged start criteria.
    geometry = np.mean((h[..., 2:5] / [2, 3, 25]) ** 2, axis=-1)
    reject = 1 - h[..., 0] * h[..., 1]
    if g is None:
        return -geometry - 4 * reject
    ok = g[..., 0]
    count = ok.min(-1)
    return (
        0.5 * count.mean(-1)
        + 0.25 * count.max(-1)
        + 0.25 * ok.mean((-1, -2))
        - 2 * reject
        - (g[..., 1] == 0).any((-1, -2))
    )


@lru_cache(maxsize=24)
def practice_state(serial):
    c, r = json.loads(serial)
    return Start(tuple(c), r)


def evaluate(job):
    serial, candidates, fingers = job
    s = practice_state(serial)
    if fingers is None:
        return np.stack([s.handoff(p, pose_only=True) for p in candidates]), None
    h, g = [], []
    for p in candidates:
        a, _, b = s.grid(p, fingers=fingers)
        h.append(a)
        g.append(b)
    return np.stack(h), np.stack(g)


def evolve(folder, n, kind):
    """Use the same starts and search variables for independent training goals."""
    import cma

    if kind not in ("pose", "room"):
        raise ValueError(kind)
    cases = earlier("practice")
    es = cma.CMAEvolutionStrategy(
        np.zeros(len(AMPS)),
        0.62,
        {"seed": 6935, "popsize": POPULATION, "verbose": -9, "bounds": [-2, 2]},
    )
    with pool(n) as workers:
        for i in range(GENERATIONS):
            # Equal counts per time step. Pair by start across preparations.
            uses = balanced(cases, 6, 9031 + i)
            subset = [cases[k] for k in uses]
            probes = None if kind == "pose" else WINDOWS[i % len(WINDOWS)]
            xs = es.ask()
            proposals = [tuple(np.round(x * AMPS, 3)) for x in xs]
            admissible = [j for j, p in enumerate(proposals) if valid(p)]
            params = [proposals[j] for j in admissible]
            assert params
            path = folder / f"{kind}_{i:02}.npz"
            keys = {
                "seeds": np.array([(c[0], c[3]) for c, r in subset]),
                "params": np.array(proposals),
                "valid": admissible,
                "fingers": probes or (),
                "keys": HANDOFF,
                "effects": EFFECTS,
            }
            if path.exists():
                with np.load(path) as z:
                    for k, v in keys.items():
                        np.testing.assert_array_equal(v, z[k])
                    h, g = z["hand"], z["grid"] if probes else None
            else:
                jobs = [(json.dumps(c), params, probes) for c in subset]
                hs, gs = zip(*workers.map(evaluate, jobs), strict=True)
                h, g = np.stack(hs), np.stack(gs) if probes else None
                np.savez_compressed(path, **keys, hand=h, grid=g if probes else [])
            per_case = utility(h, g)
            fitness = np.full(POPULATION, -10.0)
            fitness[admissible] = per_case.mean(0)
            es.tell(xs, (-fitness).tolist())
            print(
                kind,
                i + 1,
                len(params),
                "best",
                round(fitness.max(), 4),
                "mean",
                round(per_case.mean(), 4),
                "sigma",
                round(es.sigma, 3),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("commands", nargs="*", default=["pilot"])
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for task in args.commands:
        if task == "pilot":
            h, g = pilot(args.folder, args.jobs)
            print(
                json.dumps(
                    {"n": len(h), "robust": g[..., 0].min(-1).sum((0, 2)).tolist()}
                )
            )
        else:
            evolve(args.folder, args.jobs, task)
