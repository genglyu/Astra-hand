"""Compare indistinguishable current inputs. These are offline counts, never a policy."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_sim import data
from thumb_defer_source import DEST as DEFER
from thumb_interrupt import ARRIVAL, LAGS
from thumb_interrupt_evidence import kept
from thumb_notice import sensory
from thumb_notice_evidence import valid
from thumb_room_census import SUBSTEPS
from thumb_signal_trials import DEST as SIGNAL

FILES = ("alias.csv", "alias_pairs.csv")
WITNESS = (
    "series",
    "sub",
    "k",
    "view",
    "passed",
    "seed",
    "input_mn",
    "since_r_mn",
    "prior_min_mn",
    "through",
    "first_bad_pad",
    "min_load_mn",
    "span_mm",
)


def groups(x, ok):
    """Optimistic memorization cost on one finite table, with one answer per key."""
    ok = np.asarray(ok)
    if x.ndim != 2 or ok.shape != (len(x),) or ok.dtype != bool:
        raise ValueError("one Boolean result per input")
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True, axis=0)
    inv = inv.flatten()
    yes = np.bincount(inv[ok], minlength=len(n))
    no = n - yes
    mixed = (yes > 0) & (no > 0)
    first = []
    if mixed.any():
        first = np.flatnonzero(inv == np.flatnonzero(mixed)[0])
        first = [first[np.flatnonzero(ok[first] == v)[0]] for v in (False, True)]
    return {
        "n": len(ok),
        "valid": ok.sum(),
        "keys": len(n),
        "repeated": n[n > 1].sum(),
        "mixed_keys": mixed.sum(),
        "valid_in_mixed": yes[mixed].sum(),
        "invalid_in_mixed": no[mixed].sum(),
        "min_errors": np.minimum(yes, no).sum(),
    }, first


def projections(now, floor):
    # The simulated pads are rounded to 1 mN. Check exact units before grouping.
    raw = sensory(now, floor)
    rounded = []
    for a in (now, floor, raw):
        v = np.rint(a * 1000).astype(np.int64)
        np.testing.assert_allclose(a, v / 1000, rtol=0, atol=1e-14)
        rounded.append(v)
    p, f, five = rounded
    for k in LAGS:
        prefix = np.c_[f[:, :1], p[:, : k + 1]]
        np.testing.assert_array_equal(prefix.min(1), f[:, k])
        yield {
            "clock": np.zeros_like(p[:, :1]),
            "now": p[:, k : k + 1],
            "five": five[:, k],
            "history": prefix,
        }


def analyse(series, sub, seed, now, floor, ok, stats):
    if len(np.unique(seed)) != len(seed):
        raise ValueError("do not mix integration steps")
    # A useful limit for a controller asked to keep *every* earlier opportunity.
    # Use labels to select this offline subset, never to construct the input.
    prefix_ok = np.ones(len(seed), bool)
    records, witnesses = [], []
    for k, features in enumerate(projections(now, floor)):
        use = np.flatnonzero(prefix_ok & (floor[:, k] > 0.020))
        last = len(use)
        for view, values in features.items():
            keys = values[use]
            summary, pair = groups(keys, ok[use, k])
            meta = {"series": series, "sub": sub, "k": k, "view": view}
            assert summary["min_errors"] <= last
            last = summary["min_errors"]
            records.append(meta | {"total": len(seed)} | summary)
            if pair:
                np.testing.assert_array_equal(keys[pair[0]], keys[pair[1]])
            for j in pair:
                i = use[j]
                bad, through, load, span = stats[i, k, :4]
                witnesses.append(
                    meta
                    | {
                        "passed": int(ok[i, k]),
                        "seed": seed[i],
                        "input_mn": " ".join(map(str, keys[j]))
                        if view != "clock"
                        else "",
                        "since_r_mn": " ".join(map(str, features["history"][i, 1:])),
                        "prior_min_mn": features["history"][i, 0],
                        "through": int(through),
                        "first_bad_pad": int(bad),
                        "min_load_mn": round(1000 * float(load), 6),
                        "span_mm": round(float(span), 6),
                    }
                )
        prefix_ok &= ok[:, k]
    return records, witnesses


def build(series, folder, out):
    if series == 632:
        d = data(folder / "interrupt.npz")
        np.testing.assert_array_equal(d["arrival_fields"], ARRIVAL)
        now = d["arrival"][..., 4]
        floor = d["arrival"][..., 0]
        ok = kept(d)
        stats = np.concatenate(
            (d["first_pad"][..., None], d["through"][..., None], d["end_support"]),
            axis=2,
        )
    else:
        d = data(folder / "notice.npz")
        np.testing.assert_array_equal(
            d["fields"], ["first_pad", "through", "min_n", "span_mm", "retained"]
        )
        now, floor, ok, stats = d["now"], d["floor"], valid(d), d["observed"]
    np.testing.assert_array_equal(d["lags"], LAGS)
    assert (d["seed"] // 10000 == series).all()
    np.testing.assert_array_equal(
        (stats[..., 0] < 0) & (stats[..., 4] == 1) & (d["history"][:, None] == 1), ok
    )
    result, examples = [], []
    for sub in SUBSTEPS:
        ix = d["sub"] == sub
        records, pairs = analyse(
            series, sub, d["seed"][ix], now[ix], floor[ix], ok[ix], stats[ix]
        )
        result.extend(records)
        examples.extend(pairs)
        print(
            series,
            sub,
            "tick 5",
            [
                (r["view"], r["n"], r["mixed_keys"], r["min_errors"])
                for r in records
                if r["k"] == 5
            ],
        )
    for name, fields, rows in (
        (FILES[0], list(result[0]), result),
        (FILES[1], WITNESS, examples),
    ):
        with (out / name).open("w") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("series", type=int, choices=(632, 634))
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    folder = args.folder or (DEFER if args.series == 632 else SIGNAL)
    if args.verify:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            build(args.series, folder, out)
            for name in FILES:
                if (out / name).read_bytes() != (folder / name).read_bytes():
                    raise ValueError(f"input ambiguity changed in {name}")
    else:
        build(args.series, folder, folder)
