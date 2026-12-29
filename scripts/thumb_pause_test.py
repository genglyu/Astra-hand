"""Paired action timing, held-out inference, independent contact and launch veto checks."""

import csv
import json
import unittest

import numpy as np
from thumb_pause import plan
from thumb_pause_data import cases, simulate
from thumb_pause_fit import REPORT, gate, report
from thumb_pause_online import ready
from thumb_trials import trial


def table(name):
    with (REPORT / name).open() as f:
        return list(csv.DictReader(f))


class Pause(unittest.TestCase):
    def test_timing(self):
        direct = plan(False, 40)
        for lag in (40, 90, 120, 550):
            a = plan(True, lag)
            b = plan(False, lag)
            self.assertEqual(len(a), 170 + lag + 120 + 1040)
            self.assertEqual(len(b), max(110, 20 + lag) + 1040)
            np.testing.assert_array_equal(a[:20], direct[:20])
            np.testing.assert_array_equal(a[: 170 + lag], plan(True, 600)[: 170 + lag])
            np.testing.assert_array_equal(a[:-1040], plan(True, lag, 0.7)[:-1040])
            self.assertLessEqual(a[:, 10].max(), 0.314159)
        with self.assertRaises(ValueError):
            plan(True, 601)
        with self.assertRaises(ValueError):
            trial(("refined", "still", 0, 1, -1), targets=direct, prefix_ms=1)
        with self.assertRaises(ValueError):
            trial(
                ("refined", "still", 0, 1, -1),
                targets=direct,
                sides=np.zeros((1150, 1)),
            )

    def test_frozen(self):
        model, rows, summary = report(REPORT)
        self.assertEqual(json.loads((REPORT / "policy.json").read_text()), model)
        for name, data in [("summary.csv", summary), ("decisions.csv", rows)]:
            self.assertEqual(
                table(name), [{k: str(v) for k, v in r.items()} for r in data]
            )
        for eta, pick in [(89, 0), (90, 1)]:
            for residual in (0, 1000):
                self.assertEqual(
                    gate(model["shared"], [eta, 0, 0, 0, residual, 0]), pick
                )
        with self.assertRaises(ValueError):
            gate(model["shared"], [np.nan] * 6)

    def test_online(self):
        records = table("online.csv")
        ids = {(int(r["seed"]), int(r["sub"])) for r in records}
        self.assertEqual(
            ids,
            {
                (c[0], sub)
                for split in ("test", "shared")
                for sub in (1, 2)
                for c in cases(split, sub)
            },
        )
        self.assertEqual(len(ids), len(records))
        for sub in (1, 2):
            shared = [
                r for r in records if int(r["seed"]) >= 6140000 and int(r["sub"]) == sub
            ]
            self.assertEqual(sum(int(r["ok"]) for r in shared), [40, 66][sub - 1])
            self.assertEqual(sum(int(r["hold"]) for r in shared), 83)
        self.assertTrue(
            all(r["ok"] == "0" for r in records if r["status"] != "launched")
        )
        pads = np.tile([0.14, 0.0, 0.0], (5, 1))
        self.assertTrue(ready(pads))
        pads[0, 2] = 0.025
        self.assertFalse(ready(pads))

    def test_success_and_counterexample(self):
        case = next(c for c in cases("test", 1) if c[0] == 6120065)
        r, t, _, sides = simulate(case, True, 0.7)
        self.assertEqual((r["ok"], r["launch"], r["bounds"]), (1, 770, 0))
        self.assertGreater(sides[170:650].min(), 0.28)
        self.assertEqual(len(t["q"]), 1811)
        self.assertFalse(simulate(case, True, 0)[0]["ok"])
        self.assertFalse(simulate(case, False, 0)[0]["restored"])


if __name__ == "__main__":
    unittest.main()
