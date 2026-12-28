"""Pair-level uncertainty and checks for continuous trials. Uses only the score files."""

import functools
import json
import operator
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs/v4/pen"
REPS = 6000
SEED = 2184


def read(f):
    return json.loads(f.read_text())


def lines(f):
    return [json.loads(t) for t in f.read_text().splitlines()]


def diff(old, new):
    a, b = (np.asarray(x, bool).reshape(-1, 2) for x in (old, new))
    assert a.shape == b.shape and len(a) > 0
    d = 100 * (b.astype(float) - a).mean(1)
    rng = np.random.default_rng(SEED)
    res = d[rng.integers(len(a), size=(REPS, len(a)))].mean(1)
    ci = np.percentile(res, [2.5, 97.5])
    return {
        "old": int(a.sum()),
        "new": int(b.sum()),
        "n": int(a.size),
        "both_old": int(a.all(1).sum()),
        "both_new": int(b.all(1).sum()),
        "recovered": int((b & ~a).sum()),
        "lost": int((a & ~b).sum()),
        "delta_pp": float(d.mean()),
        "ci95_pp": ci.tolist(),
    }


def check(a, b):
    key = lambda r: (r["group"], r["pair"], r["sign"], r.get("seed"), r["z"])
    assert [key(r) for r in a] == [key(r) for r in b]
    for x, y in zip(a[::2], a[1::2], strict=True):
        assert (
            x["pair"] == y["pair"]
            and x["group"] == y["group"]
            and x["sign"] == -1
            and y["sign"] == 1
        )
        assert (
            x["z"][1] == -y["z"][1]
            and x["z"][:1] + x["z"][2:] == y["z"][:1] + y["z"][2:]
        )


def compare(a, b, fn, overall=True):
    check(a, b)
    groups = list(dict.fromkeys(r["group"] for r in a))
    out = {}
    if overall:
        groups = ["all", *groups]
    for g in groups:

        def apply(rows, g=g):
            results = [fn(r) for r in rows if g == "all" or r["group"] == g]
            return {k: [r[k] for r in results] for k in results[0]}

        one, two = apply(a), apply(b)
        out[g] = {k: diff(one[k], two[k]) for k in one}
    return out


def throws(r):
    shots = r["throws"]
    return {
        "first_home": shots[0]["home"],
        "all_home": all(v["home"] for v in shots),
        "all_stable": all(v["retrieved"] for v in shots),
        "all_air": all(v["toss"] for v in shots),
    }


def attempts(r):
    passed = [e["qualified"] for e in r["attempts"]]
    safe = not any(e["slip"] for e in r["attempts"])
    return {
        "first": passed[0],
        "second": passed[1],
        "third": passed[2],
        "within": any(passed),
        "all": all(passed),
        "no_drop_within": any(passed) and safe,
        "no_drop": safe,
    }


def linked_contrasts(a, b, fn):
    """Preserve both mirror signs and the linkage of the two inertia tests.

    Groups have their own random placements. Center and ends share a seed and
    initial geometry. Treat those four records as one block and stratify
    sampling by scenario. Keep the original group weights.
    """
    out = compare(a, b, fn, False)
    rng = np.random.default_rng(SEED)
    keys = list(fn(a[0]))
    total = len(a)
    summary = {k: diff([fn(r)[k] for r in a], [fn(r)[k] for r in b]) for k in keys}
    scores = np.zeros((REPS, len(keys)))
    n = 0
    for name in out:
        if name == "ends":
            continue
        design = ["center", "ends"] if name == "center" else [name]
        block = None
        ids = None
        for g in design:
            x = [r for r in a if r["group"] == g]
            y = [r for r in b if r["group"] == g]
            signature = [(r["seed"], r["pair"], r["sign"]) for r in x]
            assert ids is None or ids == signature
            ids = signature
            outcomes = np.array(
                [
                    [int(fn(s)[k]) - int(fn(r)[k]) for k in keys]
                    for r, s in zip(x, y, strict=True)
                ]
            )
            values = outcomes.reshape(-1, 2, len(keys)).sum(1)
            block = values if block is None else block + values
        n += len(block)
        choices = rng.integers(len(block), size=(REPS, len(block)))
        scores += block[choices].sum(1) * (100 / total)
    for k, ci in zip(keys, np.percentile(scores, [2.5, 97.5], axis=0).T, strict=True):
        summary[k].update(ci95_pp=ci.tolist(), independent_blocks=n)
    out["all"] = summary
    return out


def describe_field(rows):
    out = {}
    for g in ["all", *dict.fromkeys(r["group"] for r in rows)]:
        selected = [r["throws"] for r in rows if g == "all" or r["group"] == g]
        v = out[g] = {"count": len(selected)}
        for key in ("home", "retrieved", "toss"):
            mask = np.array([[s[key] for s in series] for series in selected])
            seq = np.logical_and.accumulate(mask, axis=1)
            v[key] = seq.sum(0).tolist()
            v[key + "_both"] = seq.reshape(-1, 2, seq.shape[1]).all(1).sum(0).tolist()
        for key in (
            "distance_mm",
            "angle_deg",
            "flight_ms",
            "rise_mm",
            "fall_mm",
            "turn_deg",
            "start_ms",
            "end_ms",
            "drift_mm",
        ):
            mat = np.array([[s[key] for s in series] for series in selected])
            v[key] = np.percentile(mat, [10, 50, 90], axis=0).tolist()
        for degrees in (10, 15, 20, 30, 40):
            ok = np.array(
                [
                    [s["turn_deg"] >= degrees and s["home"] for s in series]
                    for series in selected
                ]
            )
            v["home_angle_" + str(degrees)] = (
                np.logical_and.accumulate(ok, axis=1).sum(0).tolist()
            )
    return out


def readout_quality(root, mode, rows):
    path = root / mode / "balance_readout.npz"
    if not path.exists():
        return None
    y = np.array([r["z"][1] for r in rows])
    out = {}
    with np.load(path, allow_pickle=False) as f:
        for name in f.files:
            estimate = f[name]
            assert estimate.shape == y.shape and np.isfinite(estimate).all()
            out[name] = {}
            for limit in (0, 3, 6, 9):
                keep = np.abs(estimate) >= limit
                ok = estimate * y > 0
                out[name][str(limit)] = {
                    "n": len(rows),
                    "accepted": int(keep.sum()),
                    "correct": int((keep & ok).sum()),
                    "wrong": int((keep & ~ok).sum()),
                    "deferred": int((~keep).sum()),
                }
    return out


def linked_report(folder, reference=None):
    p = ROOT / folder
    if not (p / "metrics.json").exists():
        return None
    summary = {}
    for mode in read(p / "metrics.json"):
        data = read(p / mode / "rows.json")["records"]
        check(data, data)
        s = summary[mode] = {"outcomes": describe_field(data)}
        if x := readout_quality(p, mode, data):
            s["estimated_offset_cutoffs_mm"] = x
        if reference is not None:
            a = read(ROOT / reference / "rows.json")["records"]
            if len(data[0]["throws"]) == len(a[0]["throws"]):
                s["vs_reference"] = linked_contrasts(a, data, throws)
        if (p / "feedback" / "rows.json").is_file() and mode != "feedback":
            b = read(p / "feedback" / "rows.json")["records"]
            s["to_feedback"] = linked_contrasts(data, b, throws)
    return summary


def report():
    summary = {
        "method": "Paired percentile bootstrap. Field, channel and unknown contrasts are stratified by group with the two inertia designs coupled. One unit is a complete mirror pair, preserving both signs, all attempts and both controller conditions. Percentage points. This quantifies held-out scenario sampling, not learning-seed or real-world uncertainty. No adjustment for multiple exploratory contrasts.",
        "resamples": REPS,
        "seed": SEED,
    }
    summary["retry"] = compare(
        *(
            lines(ROOT / "retry" / mode / "results.jsonl")
            for mode in ("forget", "carry")
        ),
        attempts,
    )
    summary["long"] = compare(
        *(
            read(ROOT / "long" / mode / "result.json")["records"]
            for mode in ("local", "reference")
        ),
        throws,
    )
    regs = ["opposite", "mixed", "stress"]

    def spins(folder):
        return functools.reduce(
            operator.iadd, (lines(ROOT / folder / (g + ".jsonl")) for g in regs), []
        )

    summary["steady"] = compare(
        *(spins(folder) for folder in ("streak", "steady")),
        lambda r: {
            "through5": r["turns"] >= 5,
            "through20": r["turns"] >= 20,
            "twenty_and_stopped": r["success"],
        },
    )
    for name in ("landing", "chain", "turnback", "sweep", "tail", "arc"):

        def entries(condition, folder=name):
            f = ROOT / folder / condition / "rows.json"
            if f.is_file():
                return read(f)["records"]

        if not entries("combined_feedback"):
            continue
        pairs = {}
        for cond in ("tilt", "combined", "nominal"):
            active = entries(cond + "_feedback")
            if not active:
                continue
            for off in ("base", "mask", "joints"):
                a = entries(cond + "_" + off)
                if not a:
                    continue
                for one, two in zip(a, active, strict=True):
                    assert (
                        one["first_segment"] == two["first_segment"]
                        and one["first_160"] == two["first_160"]
                    )
                pairs[cond + "_" + off + "_to_feedback"] = compare(a, active, throws)
            if name != "landing":
                base = entries(cond + "_feedback", "landing")
                if base:
                    pairs[cond + "_from_landing"] = compare(base, active, throws)
        summary[name] = pairs
    for name in [
        "field",
        "channels",
        "toss_endurance",
        "field_sweep",
        "field_arc",
        "field_tail",
        "channels_sweep",
        "channels_arc",
    ]:
        ref = "field/feedback" if name not in ("field", "toss_endurance") else None
        if name.startswith("channels_"):
            ref = "field_" + name.split("_", 1)[1] + "/feedback"
        if x := linked_report(name, ref):
            summary[name] = x
    folder = ROOT / "unknown"
    if (folder / "metrics.json").is_file():
        plan = read(folder / "protocol.json")

        def group(name):
            src = [folder / name / (k + ".jsonl") for k in plan["groups"]]
            if all(f.exists() for f in src):
                return functools.reduce(operator.iadd, (lines(f) for f in src), [])

        if new := group("full"):
            for old in ["baseline", "offset_only", "forget"]:
                if data := group(old):
                    pl = linked_contrasts(data, new, attempts)
                    summary["unknown_" + old] = pl
    return summary


if __name__ == "__main__":
    d = report()
    (ROOT / "contrasts.json").write_text(
        json.dumps(d, allow_nan=False, indent=2) + "\n"
    )
    for k in ("retry", "long", "steady"):
        for name, row in d[k]["all"].items():
            print(
                k,
                name,
                row["old"],
                row["new"],
                "pp",
                np.round([row["delta_pp"], *row["ci95_pp"]], 2),
            )
