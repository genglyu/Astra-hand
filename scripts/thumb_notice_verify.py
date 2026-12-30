"""Check the discrete local rule against the frozen forest, without fitting.

The five coordinates are initial, current, current-initial, current-previous
and running minimum (all mN). Split their ranges at every forest threshold
and every integer comparison of the reduction. The two answers are constant
within each cell. Retain all cells that can contain a sensor history, even
if the simulated dynamics never reach them.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from relook_policy import infer
from thumb_defer_fit import sha
from thumb_defer_sim import data
from thumb_defer_source import DEST as PARENT
from thumb_interrupt import LAGS
from thumb_notice import FILE, frozen, sensory
from thumb_notice_rule import MODEL, Notice, _accept
from thumb_signal_trials import DEST

# Greatest integer on the <= side. Include the 20 mN monitor everywhere.
EXTRA = {
    5: ((0, 267), (1, 171), (2, -83), (4, 170), (4, 173)),
    6: ((0, 339), (2, -99), (2, -92), (3, -16), (4, 184), (4, 209)),
}
RESULT = "notice_rule.json"


def partitions(forest, k):
    cuts = [set() for _ in range(5)]
    cuts[4].add(20)
    for i, boundary in EXTRA.get(k, ()):
        cuts[i].add(boundary)
    for tree in forest:
        for node in tree:
            i, t = node[:2]
            if i < 0:
                continue
            b = int(np.floor(1000 * t))
            # Sensor rounding and the subtraction of two 0..20 N doubles
            # have far less than 1e-12 N error. The tree then reads float32.
            if (
                not float(np.float32(b / 1000 + 1e-12))
                <= t
                < float(np.float32((b + 1) / 1000 - 1e-12))
            ):
                raise ValueError("a tree threshold can split one mN bin")
            cuts[i].add(b)
    for i, axis in enumerate(cuts):
        start = -20000 if i in (2, 3) else 0
        bounds = [start - 1, *sorted(axis), 20000]
        yield [(a + 1, b) for a, b in itertools.pairwise(bounds)]


def witness(box):
    """Integer interval intersection with shared current pressure.

    Choose the smallest admissible floor to make every other bound weakest.
    There must exist an initial and previous reading no lower than that floor.
    """
    (a, b), (c, d), (e, f), (g, h), (m, _) = box
    a = max(a, m)
    current = max(m, c, a + e, m + g)
    if a > b or current > min(d, b + f, 20000 + h):
        return None
    initial = max(a, current - f)
    previous = max(m, current - h)
    x = (initial, current, current - initial, current - previous, m)
    assert all(lo <= v <= hi for v, (lo, hi) in zip(x, box, strict=True))
    assert m <= min(initial, previous, current) <= 20000 and previous <= 20000
    return x


def covers(model):
    counts = []
    for k in LAGS:
        estimator = model["local"][k]
        cells = list(itertools.product(*partitions(estimator["forest"], k)))
        values = [x for cell in cells if (x := witness(cell)) is not None]
        x = np.asarray(values)
        accepted = (infer(estimator, x / 1000)[:, 0] > model["limits"]["local"][k]) & (
            x[:, 4] > 20
        )
        actual = [_accept(k, a, b - d, b, m) for a, b, c, d, m in values]
        np.testing.assert_array_equal(accepted, actual, err_msg=f"tick {k}")
        counts.append(
            {
                "k": k,
                "total": len(cells),
                "feasible": len(values),
                "accepted": int(accepted.sum()),
            }
        )
    return counts


def replay(model, now, floor):
    x = sensory(now, floor)
    for z in (now, floor):
        np.testing.assert_allclose(z, np.rint(z * 1000) / 1000, rtol=0, atol=1e-14)
    expected = np.column_stack(
        [
            infer(model["local"][k], x[:, k])[:, 0] > model["limits"]["local"][k]
            for k in LAGS
        ]
    )
    expected = np.logical_and.accumulate(expected & (floor > 0.020), axis=1)
    got = []
    for readings, minimum in zip(now, floor, strict=True):
        rule = Notice(round(float(minimum[0]) * 1000))
        got.append(
            [rule.feed(k, round(float(p) * 1000)) for k, p in enumerate(readings)]
        )
    np.testing.assert_array_equal(got, expected)
    return {
        "histories": len(got),
        "ticks": expected.size,
        "willing": int(expected.sum()),
    }


def audit(parent, folder):
    if sha(parent / FILE) != MODEL:
        raise ValueError("wrong frozen estimate")
    model = frozen(parent)
    earlier = data(parent / "interrupt.npz")["arrival"]
    later = data(folder / "notice.npz")
    assert str(later["model"]) == MODEL
    return {
        "scope": "Boolean only, 1 mN sensor bins, original veto and feedback remain",
        "source": MODEL,
        "cells": covers(model),
        "632": replay(model, earlier[..., 4], earlier[..., 0]),
        "634": replay(model, later["now"], later["floor"]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--parent", type=Path, default=PARENT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    results = audit(a.parent, a.folder)
    path = a.folder / RESULT
    raw = json.dumps(results, indent=2) + "\n"
    if a.verify:
        if path.read_text() != raw:
            raise ValueError("notice rule report differs")
    else:
        path.write_text(raw)
    print(results["632"], results["634"])
