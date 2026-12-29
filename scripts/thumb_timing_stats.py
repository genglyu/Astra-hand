"""Reconcile Weftlark simulation runs with all matched action branches."""

import argparse
from collections import defaultdict
from pathlib import Path

from thumb_attention_stats import read
from thumb_timing import ACTIONS, DECISION, TIMES, evaluate, load_policy
from thumb_timing_data import cases, write_csv
from thumb_timing_fit import data, infer


def decide(folder):
    m = load_policy()
    frames, _, _, enc, rgb = data(folder, "test")
    for j, (slot, a) in enumerate(infer(m, enc, rgb)):
        lag = next(
            (
                i
                for i in range(len(TIMES))
                if evaluate(m[f"laggate{i}"], enc[i][j])[0] > 0
            ),
            -1,
        )
        yield {
            "seed": frames[j]["seed"],
            "timed": -1 if slot < 0 else TIMES[slot],
            "lag": -1 if lag < 0 else TIMES[lag],
            "blind": a[-1],
            **{f"at{t}": a[i] for i, t in enumerate(TIMES)},
            **{
                f"only{t}": int(evaluate(m[f"only{t}"], enc[i][j])[0] > 0)
                for i, t in enumerate(TIMES)
            },
        }


def records(folder):
    raw = {}
    for r in read(folder / "base.csv") + read(folder / "alternatives.csv"):
        k = (r["seed"], r["action"])
        assert k not in raw
        assert int(r["passed"]) == all(
            int(r[key]) for key in ("safe", "stable", "solo", "turn")
        )
        raw[k] = r
    runs = read(folder / "live.csv")
    controls = read(folder / "controls.csv")
    assert len(runs) == 4 * 1152 and len(controls) == 2 * 1152
    for j, (case, fr, d, p) in enumerate(
        zip(
            cases("test"),
            read(folder / "frames.csv"),
            read(folder / "decisions.csv"),
            read(folder / "prefix.csv"),
            strict=True,
        )
    ):
        g, s, b, mode = case
        seed = str(s)
        assert fr["seed"] == d["seed"] == p["seed"] == seed
        assert p["check1"] == raw[seed, "1"]["passed"]
        arms = {r["policy"]: r for r in runs[j * 4 : j * 4 + 4]}
        assert set(arms) == {"timed", "fixed350", "outer", "blind"}
        extra = {r["policy"]: r for r in controls[j * 2 : j * 2 + 2]}
        assert set(extra) == {"C", "outer_timed"}
        arms.update(extra)
        for policy, r in arms.items():
            assert (r["group"], int(r["seed"]), int(r["substeps"]), r["mode"]) == case
            assert r["closed"] == "1" and r["writes"] == "1150"
            assert int(r["passed"]) == all(
                int(r[k]) for k in ("safe", "turn", "stable", "solo")
            )
            shot = {
                "timed": int(d["timed"]),
                "fixed350": 350,
                "outer": 350,
                "C": 350,
                "outer_timed": int(r["shot"]),
                "blind": -1,
            }[policy]
            assert shot in (-1, *TIMES)
            assert int(r["shot"]) == shot and int(r["frames"]) == (shot >= 0)
            if policy not in ("outer", "outer_timed"):
                assert r["action"] == (
                    fr["C"]
                    if policy == "C"
                    else d[f"at{shot}" if shot >= 0 else "blind"]
                )
                paired = raw[seed, r["action"]]
                assert all(r[k] == v for k, v in paired.items() if k != "policy")
        oracle = max(int(raw[seed, str(a)]["passed"]) for a in ACTIONS)
        assert not (int(p["failed_before_catch"]) and oracle)

        def hit(a, seed=seed):
            return int(raw[seed, a]["passed"])

        scores = {name: int(r["passed"]) for name, r in arms.items()}
        scores["oracle"] = oracle
        costs = {name: int(r["frames"]) for name, r in arms.items()}
        for t in TIMES:
            scores[f"at{t}"] = hit(d[f"at{t}"])
            costs[f"at{t}"] = 1
            costs[f"only{t}"] = int(d[f"only{t}"])
            scores[f"only{t}"] = (
                scores[f"at{t}"] if costs[f"only{t}"] else scores["blind"]
            )
        # Delay all chosen shots to 360 without changing who is selected.
        scores["defer360"] = scores["at360"] if costs["timed"] else scores["blind"]
        costs["defer360"] = costs["timed"]
        for a in ACTIONS:
            scores[f"action{a}"] = hit(str(a))
            costs[f"action{a}"] = 0
        for name in ("timed", "lag"):
            t = int(d[name])
            for ms in (10, 15, 25):
                available = t >= 0 and t + ms <= DECISION
                scores[f"{name}{ms}"] = (
                    scores[f"at{t}"] if available else scores["blind"]
                )
                costs[f"{name}{ms}"] = int(t >= 0)
        assert scores["timed"] == scores["timed10"]
        yield {
            "group": g,
            "substeps": b,
            "mode": mode,
            "seed": s,
            "shot": int(d["timed"]),
            "early": int(p["failed_before_catch"]),
            "unsafe": int(arms["timed"]["safe"] == "0"),
            "score": scores,
            "cost": costs,
        }


def report(folder):
    by = defaultdict(list)
    for r in records(folder):
        for key in (
            ("all", "all", 0),
            (r["mode"], "all", 0),
            ("all", r["group"], r["substeps"]),
            (r["mode"], r["group"], r["substeps"]),
        ):
            by[key].append(r)
    for (mode, g, b), rr in by.items():
        for name in rr[0]["score"]:
            diff = [r["score"]["timed"] - r["score"][name] for r in rr]
            yield {
                "mode": mode,
                "group": g,
                "substeps": b,
                "policy": name,
                "n": len(rr),
                "passed": sum(r["score"][name] for r in rr),
                "frames": sum(r["cost"][name] for r in rr) if name != "oracle" else "",
                "timed_gain": diff.count(1),
                "timed_loss": diff.count(-1),
                "before370": sum(r["early"] for r in rr),
                "timed_unsafe": sum(r["unsafe"] for r in rr),
                "timed350": sum(r["shot"] == 350 for r in rr),
                "timed360": sum(r["shot"] == 360 for r in rr),
            }


def random_budget(folder):
    """Permute shot times, including skips, inside each of 24 matched blocks."""
    groups = defaultdict(list)
    for r in records(folder):
        groups[r["mode"], r["group"], r["substeps"]].append(r)
    assert len(groups) == 24 and all(len(rr) == 48 for rr in groups.values())
    return sum(
        sum(x["score"]["blind" if r["shot"] < 0 else f"at{r['shot']}"] for x in rr)
        / len(rr)
        for rr in groups.values()
        for r in rr
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        assert [{k: str(v) for k, v in r.items()} for r in report(args.folder)] == read(
            args.folder / "summary.csv"
        )
    else:
        write_csv(args.folder / "decisions.csv", list(decide(args.folder)))
        write_csv(args.folder / "summary.csv", list(report(args.folder)))
    print("random budget expectation", random_budget(args.folder))
