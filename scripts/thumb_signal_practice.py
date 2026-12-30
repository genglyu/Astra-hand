"""Equal-budget practice with and without variation in the release cue."""

import argparse
import json
from pathlib import Path

import numpy as np
from thumb_defer_fit import sha
from thumb_defer_sim import bundle, data, save
from thumb_defer_source import CLOCKS, DEST, ROOM, inputs
from thumb_relook_data import pool
from thumb_room_sim import EFFECTS, STEPS
from thumb_signal_motion import AMPS, ARMS, WINDOWS, ZERO, Signal, pulse

REPEATS = (17491, 36347, 79307)
GENERATIONS = 36
BATCH = 10
POP = 12
SIGMA = 0.36
RECORD = {
    "practice": "628, same starts in both arms, 5 per step per generation",
    "choose": "630, each start once per candidate at the practiced cue distribution",
    "test": "634, pre-specified five cue times and additional integer checks",
    "search": "CMA-ES, zero initial mean, bounded [-2, 2], pulse rounded to .001 mrad",
    "sigma": SIGMA,
    "repeats": REPEATS,
    "generations": GENERATIONS,
    "population": POP,
    "clocks": CLOCKS,
    "windows": WINDOWS,
    "effect_keys": EFFECTS,
    "speed_mm_s": STEPS,
    "grade": "0.65 all + 0.25 mean + 0.10 mean of turn/solo/stable - any limit - unknown",
    "install": False,
}


def utility(g):
    if g.shape[-2:] != (len(STEPS), len(EFFECTS)):
        raise ValueError("wrong grade shape")
    ok = g[..., 0] == 1
    return (
        0.65 * ok.all(-1)
        + 0.25 * ok.mean(-1)
        + 0.10 * (g[..., 2:5] == 1).mean((-2, -1))
        - (g[..., 1] == 0).any(-1)
        - np.isnan(g[..., 1]).any(-1)
    )


def coefficients(x):
    y = np.round(AMPS * x, 3)
    for p in np.atleast_2d(y):
        pulse(tuple(p))
    return y


def cases(folder):
    tr = [t for t in inputs(folder, "practice") if t[0][0] // 10000 == 628]
    cal = inputs(folder, "cal")
    if len(tr) != 348 or len(cal) != 696 or any(t[0][0] // 10000 != 630 for t in cal):
        raise ValueError("wrong practice cohorts")
    return tr, cal


def schedule(part, rep, train):
    seed = REPEATS[rep] + 411 * part
    rng = np.random.default_rng(seed)
    take = []
    for sub in (1, 2):
        idx = [i for i, (c, _) in enumerate(train) if c[3] == sub]
        take.extend(rng.permutation(idx)[: BATCH // 2])
    return np.array(take)


def delays(arm, items, seed):
    times = np.zeros(len(items), dtype=int)
    if arm == "varied":
        rng = np.random.default_rng(seed)
        for sub in (1, 2):
            idx = [i for i, (c, _) in enumerate(items) if c[3] == sub]
            order = rng.permutation(idx)
            times[order] = np.resize(CLOCKS, len(idx))
    elif arm != "punctual":
        raise ValueError("unknown practice distribution")
    return times


def evaluate(job):
    pair, cue, candidates = job
    return Signal(*pair).compare(int(cue), candidates)["grid"]


def matchup(items, cues, candidates):
    return {
        "seed": np.array([c[0] for c, _ in items]),
        "sub": np.array([c[3] for c, _ in items]),
        "wait": np.array(cues),
        "params": np.array(candidates),
    }


def compare(old, fixture):
    for k, v in fixture.items():
        np.testing.assert_array_equal(old[k], v)


def batch(workers, path, items, fixture):
    if path.is_file():
        old = data(path)
        compare(old, fixture)
        return old
    work = [
        (item, t, fixture["params"])
        for item, t in zip(items, fixture["wait"], strict=True)
    ]
    grid = np.stack(list(workers.map(evaluate, work)))
    save(path, **fixture, grid=grid)
    return fixture | {"grid": grid}


def search(train, workers=None, folder=None, saved=None):
    """Keep the entire score table. Replay CMA from it before accepting weights."""
    import cma

    top, stages = [], []
    for arm in ARMS[1:]:
        candidates = [ZERO]
        for rep, seed in enumerate(REPEATS):
            es = cma.CMAEvolutionStrategy(
                np.zeros(len(AMPS)),
                SIGMA,
                {"seed": seed, "popsize": POP, "verbose": -9, "bounds": [-2, 2]},
            )
            for stage in range(GENERATIONS):
                take = schedule(stage, rep, train)
                selected = [train[k] for k in take]
                cues = delays(arm, selected, seed + 598 * stage)
                x = es.ask()
                fixture = matchup(selected, cues, coefficients(np.asarray(x)))
                if saved is not None:
                    block = {k: saved[k][len(stages)] for k in (*fixture, "grid")}
                    compare(block, fixture)
                else:
                    path = folder / f"{arm}_{rep}_{stage:02}.npz"
                    block = batch(workers, path, selected, fixture)
                stages.append(block)
                score = utility(block["grid"]).mean(axis=0)
                es.tell(x, (-score).tolist())
                if stage + 1 in (GENERATIONS // 2, GENERATIONS):
                    candidates.append(tuple(coefficients(es.result.xfavorite)))
                if saved is None:
                    print(
                        arm,
                        rep + 1,
                        stage + 1,
                        round(score.mean(), 5),
                        round(score.max(), 5),
                        flush=True,
                    )
            candidates.append(tuple(coefficients(es.result.xbest)))
        assert len(candidates) == 10
        top.append(candidates)
    logs = bundle(stages)
    logs["selected"] = np.array(top)
    if saved is not None:
        compare(saved, logs)
    return logs


def choose(cal, models, workers=None, folder=None, saved=None):
    blocks = []
    for j, arm in enumerate(ARMS[1:]):
        cues = delays(arm, cal, 702203)
        fixture = matchup(cal, cues, models[j])
        if saved is not None:
            block = {k: saved[k][j] for k in (*fixture, "grid")}
            compare(block, fixture)
        else:
            groups = []
            for i in range(0, len(cal), 20):
                path = folder / f"cal_{arm}_{i:04}.npz"
                subset = cal[i : i + 20]
                group = matchup(subset, cues[i : i + 20], models[j])
                groups.append(batch(workers, path, subset, group)["grid"])
                print(arm, "calibration", i + len(subset), len(cal), flush=True)
            block = fixture | {"grid": np.concatenate(groups)}
        blocks.append(block)
    out = bundle(blocks)
    out["scores"] = utility(out["grid"]).mean(1)
    out["winner"] = out["scores"].argmax(-1)
    if saved is not None:
        compare(saved, out)
    return out


def write(folder, parent, selection, verify):
    raw = {
        "study": RECORD,
        "previous": sha(ROOM / "policy.json"),
        "practice": {k: sha(folder / k) for k in ("search.npz", "choose.npz")},
        "upstream": {k: sha(parent / k) for k in ("practice.npz", "cal.npz")},
        "params": {"original": ZERO},
        "calibration": {},
    }
    for i, arm in enumerate(ARMS[1:]):
        j = int(selection["winner"][i])
        raw["params"][arm] = selection["params"][i, j].tolist()
        z = selection["grid"][i]
        raw["calibration"][arm] = {
            "choice": j,
            "scores": selection["scores"][i].tolist(),
            "three": (z[..., 0] == 1).all(-1).sum(0).tolist(),
            "limits": (z[..., 1] == 0).any(-1).sum(0).tolist(),
            "by_time": dict(
                zip(
                    map(str, CLOCKS),
                    [int((selection["wait"][i] == t).sum()) for t in CLOCKS],
                    strict=True,
                )
            ),
        }
        print(arm, j, raw["calibration"][arm]["three"], flush=True)
    encoded = (json.dumps(raw, separators=(",", ":"), allow_nan=False) + "\n").encode()
    file = folder / "pulse.json"
    if verify or file.exists():
        if file.read_bytes() != encoded:
            raise ValueError("different corrections")
    else:
        file.write_bytes(encoded)
    print(file, sha(file), flush=True)


def check_zero(cal, parent, selection):
    old = data(parent / "cal.npz")
    for i in range(2):
        compare(
            selection | {"seed": selection["seed"][i], "sub": selection["sub"][i]},
            {"seed": old["seed"], "sub": old["sub"]},
        )
        target = old["grid"][np.arange(len(cal)), selection["wait"][i] // 5, 0]
        np.testing.assert_array_equal(selection["grid"][i, :, 0], target)


def practice(folder, parent, jobs, verify=False):
    tr, cal = cases(parent)
    if verify:
        model = search(tr, saved=data(folder / "search.npz"))
        selection = choose(cal, model["selected"], saved=data(folder / "choose.npz"))
    else:
        parts = folder / "parts"
        parts.mkdir(parents=True, exist_ok=True)
        with pool(jobs) as w:
            model = search(tr, w, parts)
            save(folder / "search.npz", **model)
            selection = choose(cal, model["selected"], w, parts)
            save(folder / "choose.npz", **selection)
    check_zero(cal, parent, selection)
    write(folder, parent, selection, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--parent", type=Path, default=DEST)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    practice(a.folder, a.parent, a.jobs, a.verify)
