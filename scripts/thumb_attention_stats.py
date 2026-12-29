"""Audit matched action reuse, simulation verdicts and exposure denominators."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import thumb_attention as policy
from thumb_attention_trials import suite


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return row["group"], int(row["seed"]), int(row["substeps"])


def audit(folder, n=256, transfer=96):
    outcomes = defaultdict(dict)
    for r in read(folder / "physics.csv"):
        a = int(r["action"])
        batch = outcomes[key(r)]
        assert a not in batch and r["closed"] == "1" and r["writes"] == "1150"
        assert int(r["passed"]) == all(
            int(r[k]) for k in ("safe", "turn", "solo", "stable")
        )
        batch[a] = r
    samples = read(folder / "samples.csv")
    assert list(map(key, samples)) == list(suite(n, transfer)) and len(samples) == len(
        outcomes
    )
    records = []
    for r in samples:
        group, seed, sub = key(r)
        batch = outcomes[key(r)]
        obs = [float(r["x"]), float(r["y"])] if r["x"] else None
        c = policy.choose(policy.rules()[1], obs)
        assert int(r["C"]) == c and set(batch) == {1, 3, c}
        assert [a for a, v in batch.items() if v["policy"] == "guard"] == [
            int(r["guard_action"])
        ]
        base = int(batch[c]["passed"])
        for sensor in ("normal", "noisy", "shift"):
            x = [int(r[f"{sensor}_{i}"]) for i in range(25)]
            for name in ("C", "guard", "sparse", "joint", "fixed", "band"):
                req = policy.decide(1 if name == "fixed" else name, x)
                look = int(req == "C")
                a = c if look else req
                v = batch[a]
                passed = int(v["passed"])
                if name == "guard" and sensor == "normal":
                    assert [a, look, passed] == [
                        int(r[k]) for k in ("guard_action", "guard_frames", "passed")
                    ]
                records.append(
                    {
                        "sensor": sensor,
                        "group": group,
                        "substeps": sub,
                        "policy": name,
                        "frames": look,
                        "passed": passed,
                        "gain": int(passed > base),
                        "loss": int(passed < base),
                        "unsafe": 1 - int(v["safe"]),
                        "switch": int(a != c),
                        "rescued": int(base > int(batch[1]["passed"])),
                        "split": "test" if seed < 1400000 else "transfer",
                    }
                )
    return records


def summarize(records):
    totals = defaultdict(list)
    for r in records:
        for g, b in ((r["group"], r["substeps"]), ("all", 0)):
            totals[r["sensor"], r["split"], g, b, r["policy"]].append(r)
    for (sensor, split, g, b, p), rs in totals.items():
        yield dict(
            sensor=sensor,
            split=split,
            group=g,
            substeps=b,
            policy=p,
            n=len(rs),
            **{
                k: sum(r[k] for r in rs)
                for k in (
                    "frames",
                    "passed",
                    "gain",
                    "loss",
                    "unsafe",
                    "switch",
                    "rescued",
                )
            },
        )


def second(folder):
    from thumb_attention_data import cases

    rows = read(folder / "pairs.csv")
    totals = defaultdict(list)
    assert len(rows) == 3072
    for spec, b, v in zip(cases(1500000, 256), rows[::2], rows[1::2], strict=True):
        g, _seed, sub = spec
        assert key(b) == key(v) == spec and b["policy"] == "C" and v["policy"] == "band"
        assert b["frames"] == "1" and b["sum_ip"] == v["sum_ip"]
        assert all(
            r["writes"] == "1150"
            and r["closed"] == "1"
            and int(r["passed"])
            == all(int(r[k]) for k in ("turn", "stable", "solo", "safe"))
            for r in (b, v)
        )
        x = [0] * 24 + [int(v["sum_ip"])]
        req = policy.decide("band", x)
        assert int(v["frames"]) == (req == "C")
        assert int(v["action"]) == (int(b["action"]) if req == "C" else req)
        if b["action"] == v["action"]:
            assert all(b[k] == v[k] for k in b if k not in ("policy", "frames"))
        for k in [(g, sub), ("all", 0)]:
            totals[k].append((b, v))
    for (g, sub), pairs in totals.items():
        yield {
            "group": g,
            "substeps": sub,
            "n": len(pairs),
            "C": sum(int(b["passed"]) for b, v in pairs),
            "band": sum(int(v["passed"]) for b, v in pairs),
            "frames": sum(int(v["frames"]) for b, v in pairs),
            "gain": sum(v["passed"] > b["passed"] for b, v in pairs),
            "loss": sum(v["passed"] < b["passed"] for b, v in pairs),
            "unsafe_C": sum(b["safe"] == "0" for b, v in pairs),
            "unsafe_band": sum(v["safe"] == "0" for b, v in pairs),
        }


def write(file, table):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    write(args.folder / "summary.csv", list(summarize(audit(args.folder))))
    write(args.folder / "second.csv", list(second(args.folder)))
