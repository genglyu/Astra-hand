"""Offline decision boundaries, matched evidence, and live replay invariants."""

import unittest
from pathlib import Path

import numpy as np
from thumb_attention_stats import read
from thumb_inspect_data import action
from thumb_inspect_review import inspect, review, route
from thumb_trials import conditions

ROOT = Path(__file__).resolve().parents[1] / "reports/pen/thumb_inspect"


class Inspection(unittest.TestCase):
    def test_factorial(self):
        rows = read(ROOT / "factors.csv")
        self.assertEqual(len({(r["seed"], r["group"]) for r in rows}), 19 * 128)
        for i in range(10):
            for full, mix in zip(conditions(i, 15), conditions(i, "mix"), strict=True):
                np.testing.assert_array_equal(full, mix)
            self.assertEqual(conditions(i, 47)[1][1], 0)
        full = {r["seed"]: r["passed"] for r in rows if r["group"] == "15"}
        old = read(ROOT.parent / "thumb_probe/shifted.csv")
        self.assertEqual(
            full,
            {
                r["seed"]: r["passed"]
                for r in old
                if r["group"] == "mix" and r["stress"] == "normal"
            },
        )

    def test_prefix(self):
        for p in range(3):
            for a in range(3):
                np.testing.assert_array_equal(action(0, 0)[:20], action(p, a)[:20])
                np.testing.assert_array_equal(action(p, a)[:110], action(p, 0)[:110])
        r = read(ROOT / "local.csv")
        self.assertEqual(len({(x["policy"], x["seed"]) for x in r}), 6 * 160)
        self.assertEqual(
            [
                sum(int(x["passed"]) for x in r if x["policy"] == k)
                for k in ("A", "B", "C", "D", "E", "E2")
            ],
            [26, 22, 27, 41, 33, 30],
        )

    def test_last_needed_sample(self):
        ok = (1200, 250, 360, 200)
        blank = (0, 0, 0, 0)
        self.assertEqual(route({100: 0}, None, None), ("replan", 0, 100))
        pads = {100: 1, 600: 1, 610: 1}
        self.assertEqual(route(pads, ok, None), ("head", 1, 610))
        self.assertEqual(route({**pads, 610: 0}, blank, None), ("contact", 1, 610))
        self.assertEqual(route({**pads, 1710: 1}, blank, blank), ("unknown", 2, 1710))
        self.assertEqual(route({**pads, 1710: 0}, blank, ok), ("lost_support", 2, 1710))
        self.assertEqual(route({**pads, 1710: 1}, blank, ok), ("lift", 2, 1710))

    def test_recompute(self):
        for name, fn in [("inspection", inspect), ("review", review)]:
            self.assertEqual(
                read(ROOT / f"{name}.csv"),
                [
                    {k: "" if v is None else str(v) for k, v in r.items()}
                    for r in fn(ROOT)
                ],
            )
        rows = read(ROOT / "review.csv")
        self.assertEqual(len({(r["group"], r["seed"], r["screen"]) for r in rows}), 256)
        for screen in ("0", "1"):
            z = [x for x in rows if x["screen"] == screen]
            self.assertEqual(sum(int(x["complete"]) for x in z), 67 - int(screen))
            self.assertEqual(sum(int(x["lift"]) for x in z), 69 * int(screen))
            self.assertEqual(sum(x["seen"] == "1" and x["spin"] == "0" for x in z), 2)


if __name__ == "__main__":
    unittest.main()
