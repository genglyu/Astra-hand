"""Summarize paired controller tests without treating frames as independent trials."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from demo import OUT
from edge import BUNDLE
from experiment import DOMAINS, POLICIES


def paired(candidate, baseline, rng):
    d = candidate.astype(int) - baseline
    # Each resampled index is a shared initial condition, including sensor noise.
    # A multinomial over paired outcomes is the bootstrap of this ternary vector.
    counts = np.bincount(d + 1, minlength=3)
    boot = rng.multinomial(len(d), counts / len(d), size=30000)
    pp = 100 * (boot[:, 2] - boot[:, 0]) / len(d)
    return {
        "extra_successes": int(counts[2]),
        "lost_successes": int(counts[0]),
        "delta_percentage_points": float(100 * d.mean()),
        "paired_percentile_95_pp": np.percentile(pp, [2.5, 97.5]).tolist(),
    }


def describe(obj):
    rows = obj["trials"]
    assert len(rows) == obj["n"]
    rng = np.random.default_rng(obj["seed"] + 4)
    for pair in rows:
        assert [r["policy"] for r in pair] == list(POLICIES)
        for field in ("mass_g", "friction", "delta", "seed"):
            assert all(x[field] == pair[0][field] for x in pair)
    ok = {
        mode: np.array([a["passed"] for a in rec])
        for mode, rec in zip(POLICIES, zip(*rows))
    }
    stats = {}
    for mode, rec in zip(POLICIES, zip(*rows)):
        stats[mode] = {
            "successes": int(ok[mode].sum()),
            "pct": float(100 * ok[mode].mean()),
            "peak_endpoint_speed_p50_95_99_m_s": np.percentile(
                [a["max_endpoint_m_s"] for a in rec], [50, 95, 99]
            ).tolist(),
            "side_pad_peak_p50_95_99_N": np.percentile(
                [a["max_side_load_n"] for a in rec], [50, 95, 99]
            ).tolist(),
            "command_violations": int(sum(a["command_limit_violations"] for a in rec)),
            "projection_too_small": sum(a["min_projection"] <= 0.08 for a in rec),
            "turns_outside_tolerance": sum(abs(a["turns"] - 2) >= 0.06 for a in rec),
        }
    tests = [
        ("tuned", "fixed"),
        ("joint", "tuned"),
        ("binary", "joint"),
        ("delayed", "joint"),
        ("force", "joint"),
        ("force", "delayed"),
    ]
    comparisons = {f"{a}_minus_{b}": paired(ok[a], ok[b], rng) for a, b in tests}
    return {
        "n": len(rows),
        "seed": obj["seed"],
        "controllers": stats,
        "comparisons": comparisons,
    }


def report(path, model, domains):
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    results = {"model_sha256": digest}
    for name in domains:
        obj = json.loads((path / f"{name}.json").read_text())
        if obj["model_sha256"] != digest or obj["domain"] != name:
            raise ValueError(f"Re-run evaluation for {name} using current weights")
        data = describe(obj)
        print(
            name, data["n"], {k: v["successes"] for k, v in data["controllers"].items()}
        )
        for label, value in data["comparisons"].items():
            lo, hi = value["paired_percentile_95_pp"]
            print(
                f"  {label} {value['delta_percentage_points']:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]"
            )
        results[name] = data
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "edge")
    parser.add_argument("--model", type=Path, default=BUNDLE)
    parser.add_argument("--domain", nargs="+", default=list(DOMAINS))
    args = parser.parse_args()
    (args.out / "summary.json").write_text(
        json.dumps(report(args.out, args.model, args.domain), indent=2) + "\n"
    )
