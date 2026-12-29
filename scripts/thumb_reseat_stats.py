"""Export paired results and recompute denominators, intervention costs and failure counts."""

import sys
from pathlib import Path
from shutil import copyfile
from statistics import mean

from scipy.stats import binomtest
from thumb_attention_stats import read
from thumb_reseat import MOVES
from thumb_timing_data import write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/pen/thumb_reseat"


def archive(folder):
    OUT.mkdir(exist_ok=True, parents=True)
    for name in ("grid", "high", "half", "replay"):
        copyfile(folder / f"{name}.csv", OUT / f"{name}.csv")
    for src, platform in [(folder, "wrist"), (folder / "body", "body")]:
        copyfile(src / "policy.npz", ROOT / f"controls/thumb_reseat_{platform}.npz")
        copyfile(src / "policies.csv", OUT / f"{platform}.csv")
        copyfile(src / "live.csv", OUT / f"{platform}_live.csv")
        rows = []
        for k in MOVES:
            for r in read(src / f"k{k}.csv"):
                rows.append(
                    {
                        key: r[key]
                        for key in (
                            "seed",
                            "move",
                            "launch",
                            "passed",
                            "safe",
                            "turn",
                            "solo",
                            "stable",
                        )
                    }
                    | {"warning_ms": r.get("warning_ms", 0)}
                )
        write_csv(OUT / f"{platform}_choices.csv", rows)


def tables(root=OUT):
    for platform, n, total in [("wrist", 320, 608), ("body", 64, 192)]:
        policies = read(root / f"{platform}.csv")
        choices = read(root / f"{platform}_choices.csv")
        live = read(root / f"{platform}_live.csv")
        lookup = {(x["seed"], x["move"], x["launch"]): x for x in choices}
        assert len(lookup) == len(choices) == 18 * total
        for x in choices:
            assert not int(x["warning_ms"]) or x["safe"] == x["passed"] == "0"
            assert int(x["passed"]) == int(
                all(int(x[f]) for f in ("safe", "turn", "solo", "stable"))
            )
        index = {(x["seed"], x["policy"]): x for x in policies}
        assert len(index) == len(policies) == n * 12
        assert len({(x["seed"], x["policy"]) for x in live}) == len(live) == 2 * n
        for x in live:
            assert x["policy"] in ("before_request", "request")
            y = index[x["seed"], x["policy"]]
            assert all(y[k] == v for k, v in x.items())
        for x in policies:
            z = lookup[x["seed"], x["move"], x["launch"]]
            assert all(x[k] == v for k, v in z.items() if k != "warning_ms")
            opt = [
                int(lookup[x["seed"], str(k), str(a)]["passed"])
                for k in MOVES
                for a in range(3)
            ]
            assert max(opt) == int(x["possible"]) and max(opt[:3]) == int(
                x["still_possible"]
            )
        for split in dict.fromkeys(r["set"] for r in policies):
            for name in dict.fromkeys(r["policy"] for r in policies):
                rows = [
                    r for r in policies if r["set"] == split and r["policy"] == name
                ]
                assert len(rows) == (64 if split == "body" else 160)
                comp = {
                    "before": "still_early",
                    "preset_early": "still_early",
                    "request": "still_request",
                    "preset_request": "still_request",
                }.get(name, "still")
                diff = [
                    int(r["passed"]) - int(index[r["seed"], comp]["passed"])
                    for r in rows
                ]
                gain = diff.count(1)
                loss = diff.count(-1)
                yield {
                    "set": split,
                    "policy": name,
                    "total": len(rows),
                    "passed": sum(int(r["passed"]) for r in rows),
                    "frames": sum(int(r["first"]) + int(r["second"]) for r in rows),
                    "skipped": sum(r["first"] == r["second"] == "0" for r in rows),
                    "unsafe_or_invalid": sum(1 - int(r["safe"]) for r in rows),
                    "warnings": sum(
                        int(lookup[r["seed"], r["move"], r["launch"]]["warning_ms"]) > 0
                        for r in rows
                    ),
                    "reference": comp,
                    "gain": gain,
                    "loss": loss,
                    "p": round(binomtest(gain, gain + loss).pvalue, 7)
                    if gain + loss
                    else 1.0,
                    "possible": sum(int(r["possible"]) for r in rows),
                    "still_possible": sum(int(r["still_possible"]) for r in rows),
                    "travel_mrad": round(
                        mean(float(r["travel_mrad"]) for r in rows), 4
                    ),
                    "min_support_ms": min(int(r["support_ms"]) for r in rows),
                    **{
                        f"mae_{k}": round(mean(abs(float(r[k]) - v) for r in rows), 5)
                        for k, v in [
                            ("y_mm", 15.36790651),
                            ("rel_mm", -5.50541585),
                            ("vy", -14.96758818),
                        ]
                    },
                }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        archive(Path(sys.argv[1]))
        write_csv(OUT / "summary.csv", list(tables()))
    else:
        assert read(OUT / "summary.csv") == [
            {k: str(v) for k, v in row.items()} for row in tables()
        ]
