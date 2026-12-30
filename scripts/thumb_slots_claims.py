"""Small offline examples about *when* a hand may make a choice.

No actuator, permissions or new protocol fields. Run --verify with the JSON alone.
Use --source as well to check the excerpt against all 632 trajectories (NumPy).
"""

import argparse
import hashlib
import json
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "reports/pen/thumb_defer"
NAME = "claims.json"
MOVES = ("options", "aim")
DELTA = (0, -1, 1)
TIMES = (0, 5, 10, 15, 20)
EXAMPLES = (6320047, 6320136, 6324294)
# The last two orders are explanations using outcomes unavailable at decision time.
CASES = (
    (6320047, "options", [0, 20], "pass"),
    (6320047, "options", [0, 1, 20], "unknown"),
    (6320047, "options", [0, 1, 10, 20], "fail"),
    (6320047, "options", [0, 5, 10, 15, 20], "fail"),
    (6320047, "aim", [0, 5, 15, 20], "pass"),
    (6320047, "after_cue", [0, 10, 20], "fail"),
    (6320136, "after_cue", [5], "fail"),
    (6320136, "after_disturbance", [5], "pass"),
    (6324294, "before_cue", list(TIMES), "fail"),
    (6324294, "after_cue", list(TIMES), "pass"),
)


def combine(states, require_all):
    states = set(states)
    if not states or not states <= {"unknown", "pass", "fail"}:
        raise ValueError("expected non-empty findings")
    decisive, other = ("fail", "pass") if require_all else ("pass", "fail")
    if decisive in states:
        return decisive
    return "unknown" if "unknown" in states else other


def review(branches, order, times):
    """Enumerate possibilities. An existential pass supplies no actual selector."""
    if (
        not times
        or any(type(t) is not int or t < 0 for t in times)
        or times != sorted(set(times))
    ):
        raise ValueError("need distinct ordered integer times")
    table = {}
    for row in branches:
        t = row["ms"]
        if type(t) is not int or t < 0 or t in table:
            raise ValueError("ambiguous branch")
        table[t] = {}
        for move in MOVES:
            trials = row[move]
            if len(trials) != len(DELTA) or any(
                type(x) is not int or x not in (0, 1) for x in trials
            ):
                raise ValueError("need three measured outcomes per move")
            table[t][move] = ["pass" if x else "fail" for x in trials]

    def outcome(t, move, delta):
        if t not in table:
            return "unknown"
        return table[t][move][delta]

    def robust(t, move):
        return combine((outcome(t, move, d) for d in range(len(DELTA))), True)

    def fixed(move):
        return combine((robust(t, move) for t in times), True)

    if order in MOVES:
        return fixed(order)
    if order == "before_cue":
        return combine((fixed(move) for move in MOVES), False)
    if order == "after_cue":
        return combine(
            (combine((robust(t, move) for move in MOVES), False) for t in times),
            True,
        )
    if order == "after_disturbance":
        return combine(
            (
                combine((outcome(t, move, d) for move in MOVES), False)
                for t in times
                for d in range(len(DELTA))
            ),
            True,
        )
    raise ValueError("unknown order of decisions")


def verify(record):
    if (
        record["purpose"] != "offline_only"
        or record["integration_us"] != 500
        or record["control_us"] != 1000
        or record["vy_mm_s"] != list(DELTA)
        or record["checks"] != list(map(list, CASES))
    ):
        raise ValueError("different case definitions")
    for seed, order, times, expected in CASES:
        result = review(record["cases"][str(seed)], order, times)
        if result != expected:
            raise ValueError((seed, order, times, result, expected))


def extract(folder):
    import numpy as np

    path = folder / "test.npz"
    with np.load(path, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["lenses"], MOVES)
        np.testing.assert_array_equal(d["clocks"], TIMES)
        np.testing.assert_array_equal(d["steps"], DELTA)
        assert d["effects"][0] == "ok"
        assert tuple(d["held"][3:5]) == ("retained", "released")
        assert tuple(d["handoff"][:2]) == ("ready", "restored")
        grid = d["grid"]
        assert np.isin(grid[..., 0], [0, 1]).all()
        assert (d["hand"][..., 0] == 1).all() and np.isfinite(grid[..., :5]).all()
        assert np.array_equal(
            grid[..., 0] == 1,
            (d["history"][:, None, None, None] == 1)
            & (d["hold"][..., 3, None, None] == 1)
            & (d["hand"][..., 1, None] == 1)
            & (grid[..., 1:5] == 1).all(-1),
        )
        grade = grid[..., 0] == 1
        seeds, sub = d["seed"], d["sub"]
    totals, cases = {}, {}
    for h in (1, 2, 4):
        local = sub == h
        a, keys = grade[local], seeds[local]
        assert len(keys) > 0 and len(set(keys)) == len(keys)
        fixed = a.all(3).all(1).any(1)
        after_cue = a.all(3).any(2)
        after_speed = a.any(2).all(2)
        hole = (
            ~after_cue
            & np.maximum.accumulate(after_cue, axis=1)
            & np.maximum.accumulate(after_cue[:, ::-1], axis=1)[:, ::-1]
        )
        gains = after_speed & ~after_cue
        assert not (after_cue & ~after_speed).any()
        assert not (fixed & ~after_cue.all(1)).any()
        totals[str(h)] = {
            "starts": len(keys),
            "any_one_time": int(after_cue.any(1).sum()),
            "all_times_after_cue": int(after_cue.all(1).sum()),
            "all_times_before_cue": int(fixed.sum()),
            "interior_gap": int(hole.any(1).sum()),
            "hindsight_only_start_times": int(gains.sum()),
            "hindsight_only_starts": int(gains.any(1).sum()),
        }
        if h == 2:
            for seed in EXAMPLES:
                (i,) = np.flatnonzero(keys == seed)
                cases[str(seed)] = [
                    {"ms": t}
                    | {m: a[i, j, k].astype(int).tolist() for k, m in enumerate(MOVES)}
                    for j, t in enumerate(TIMES)
                ]
    result = {
        "purpose": "offline_only",
        "source": {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "integration_us": 500,
        "control_us": 1000,
        "vy_mm_s": list(DELTA),
        "cases": cases,
        "checks": list(map(list, CASES)),
        "totals_by_sub": totals,
    }
    verify(result)
    return (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=DEST)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--source", action="store_true")
    args = p.parse_args()
    path = args.folder / NAME
    if not args.verify:
        if not args.source:
            p.error("use --verify for the JSON alone or --source to make it")
        path.write_bytes(extract(args.folder))
    elif args.source and path.read_bytes() != extract(args.folder):
        raise ValueError("archived excerpt differs from branch table")
    verify(json.loads(path.read_bytes()))
    print(f"{len(CASES)} timing checks passed", path)
