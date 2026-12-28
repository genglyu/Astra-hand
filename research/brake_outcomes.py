"""Compare the original signal gate to post-hoc object measurements, never to control the hand."""

import argparse
import json
from pathlib import Path

import numpy as np
from brake_report import DEST, table
from pass_policy import END

BRAKE = {"brake_radius", "brake_angle", "com_span", "brake_drift", "brake_support"}


def gather(folder, path):
    records = []
    manifest = json.loads((path / "manifest.json").read_text())
    for e in manifest["episodes"]:
        source = folder / e["source"]
        episodes = list(
            map(json.loads, (source / "results.jsonl").read_text().splitlines())
        )
        (row,) = [v for v in episodes if v["id"] == e["episode"]]
        spins = [v for v in row["events"] if v["state"] == "spin"]
        assert len(spins) == e["spins"]
        if not spins:
            continue
        with np.load(source / e["filename"], allow_pickle=False) as f:
            support = f["support"]
        first_violation = min(
            row["violations_ms"].values(), default=row["elapsed_ms"] + 1
        )
        for i, (event, r) in enumerate(zip(spins, row["spin"], strict=True)):
            stop = event["t"] + event["probe_ms"] + END
            assert r["prefix_safe"] == (stop < first_violation)
            records.append(
                {
                    "source": e["source"],
                    "episode": e["episode"],
                    "number": i + 1,
                    "end_ms": stop,
                    "first_violation_or_end_plus_one_ms": first_violation,
                    "stop_support_ms": int(
                        np.sum(support[stop - 500 : stop, event["side"]] > 0.005)
                    ),
                    **{
                        k: r[k]
                        for k in (
                            "stop_span_mm",
                            "stop_drift_deg",
                            "net",
                            "five",
                            "valid",
                            "reasons",
                            "success",
                            "prefix_safe",
                        )
                    },
                }
            )
    (path / "outcomes.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )


def verify(path, write):
    windows = json.loads((path / "manifest.json").read_text())["windows"]
    evidence = json.loads((path / "outcomes.json").read_text())
    with np.load(path / "reference.npz", allow_pickle=False) as f:
        v = f["speeds"]
    rows = []
    for k, (x, w) in enumerate(zip(evidence, windows, strict=True)):
        assert all(x[j] == w[j] for j in ("source", "episode", "number", "end_ms"))
        reasons = set(x["reasons"])
        assert "interrupted" not in reasons and x["success"] == (not reasons)
        assert x["prefix_safe"] == (
            x["end_ms"] < x["first_violation_or_end_plus_one_ms"]
        )
        assert x["five"] == (x["valid"] == 5)
        assert ("brake_angle" in reasons) == (abs(x["net"] - 5.0) >= 0.06)
        assert ("com_span" in reasons) == (x["stop_span_mm"] >= 2.0)
        assert ("brake_drift" in reasons) == (x["stop_drift_deg"] >= 7.0)
        assert ("brake_support" in reasons) == (x["stop_support_ms"] <= 475)
        speed = abs(v[k, :, 13:])
        assert np.isclose(np.quantile(speed.max(axis=1), 0.9), w["brake_speed"])
        rows.append(
            {
                "source": x["source"],
                "episode": x["episode"],
                "number": x["number"],
                "brake_speed": w["brake_speed"],
                "peak_axis": int(speed.max(axis=0).argmax()) + 13,
                "velocity_veto": w["brake_speed"] >= 0.28,
                "retained": w["retained"],
                "visual": w["visual"],
                "span_mm": x["stop_span_mm"],
                "drift_deg": x["stop_drift_deg"],
                "support_ms": x["stop_support_ms"],
                "object_brake_ok": not bool(BRAKE & reasons),
                "full_turn_ok": x["success"],
                "prefix_ok": x["prefix_safe"],
                "turn_and_prefix_ok": x["prefix_safe"] and x["success"],
                "brake_reasons": " ".join(sorted(BRAKE & reasons)),
            }
        )
    table(path / "outcomes.csv", rows, write)
    for group in ("velocity_veto", "retained", "other"):
        a = [
            r
            for r in rows
            if (
                "velocity_veto"
                if r["velocity_veto"]
                else "retained"
                if r["retained"]
                else "other"
            )
            == group
        ]
        print(
            path.name,
            group,
            len(a),
            *(
                sum(x[k] for x in a)
                for k in (
                    "object_brake_ok",
                    "full_turn_ok",
                    "turn_and_prefix_ok",
                    "visual",
                )
            ),
            "peak17",
            sum(x["peak_axis"] == 17 for x in a),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to check labels")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path)
    p.add_argument("--dir", type=Path, default=DEST)
    p.add_argument("--fresh", action="store_true")
    opt = p.parse_args()
    path = opt.dir / ("fresh" if opt.fresh else "stress")
    if opt.extract:
        gather(opt.extract, path)
    verify(path, opt.extract is not None)
