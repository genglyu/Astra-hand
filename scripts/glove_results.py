"""Numerical helpers shared by the offline glove study reports."""

import csv
import json

import numpy as np


def load(path, count=None):
    rows = json.loads(path.read_text())
    if count is not None and len(rows) != count:
        raise ValueError(f"{path} contains {len(rows)} rows, expected {count}")
    return rows


def save(dst, table, rows):
    with (dst / f"{table}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pick(record, keys):
    return {k: record[k] for k in keys}


def describe(values):
    u = np.percentile(values, [0, 50, 95, 100]).tolist()
    return dict(zip(("min", "median", "p95", "max"), u, strict=True))


def paired(x, y, *, reduction=False):
    """Row-matched median effect with a hand-level percentile bootstrap."""
    a, b = np.asarray(x), np.asarray(y)
    if a.shape != b.shape or a.ndim != 1 or not (np.isfinite(a + b)).all():
        raise ValueError("Mismatched paired measurements")
    if reduction and not np.all(a > 0):
        raise ValueError("Need a positive baseline")
    z = 100 * (1 - b / a) if reduction else b - a
    rng = np.random.default_rng(692724205)
    reps = np.concatenate(
        [np.median(rng.choice(z, (250, len(z))), axis=1) for _ in range(40)]
    )
    return {
        "pairs": len(z),
        **describe(z),
        "median_ci95": np.percentile(reps, [2.5, 97.5]).tolist(),
        "lower_in_second": int((b < a).sum()),
    }


def compare(a, b, key, *, reduction=False):
    if a.keys() != b.keys():
        raise ValueError("Mismatched trials")
    ids = sorted(a)
    return paired(
        [a[k][key] for k in ids], [b[k][key] for k in ids], reduction=reduction
    )


def summarize(rows, keys):
    return {"n": len(rows), **{k: describe([r[k] for r in rows]) for k in keys}}
