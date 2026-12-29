"""Regression checks for action timing, prefix isolation and matched evaluation."""

import unittest

import numpy as np
from thumb_reseat import MOVES, Local, vote
from thumb_reseat_data import motion, reference
from thumb_reseat_stats import OUT, ROOT, read, tables


class Reseat(unittest.TestCase):
    def test_archive(self):
        rows = list(tables())
        self.assertEqual(
            [{k: str(v) for k, v in x.items()} for x in rows], read(OUT / "summary.csv")
        )
        self.assertEqual(len(rows), 36)
        for split, passed, shots in (
            ("fresh", 40, 102),
            ("repeat", 31, 98),
            ("body", 20, 4),
        ):
            r = next(x for x in rows if x["set"] == split and x["policy"] == "request")
            self.assertEqual((r["passed"], r["frames"]), (passed, shots))
            self.assertEqual(r["min_support_ms"], 80)
        self.assertEqual(len(read(OUT / "grid.csv")), 32 * 61)
        self.assertEqual(len(read(OUT / "high.csv")), 10 * 16 * 3)
        half = read(OUT / "half.csv")
        self.assertEqual(len({(x["policy"], x["seed"]) for x in half}), 640)

    def test_steps(self):
        runs = read(OUT / "replay.csv")
        self.assertEqual(
            len({(r["seed"], r["policy"], r["substeps"]) for r in runs}), 960
        )
        for name, counts in (("request", [40, 13, 2]), ("still_request", [25, 51, 29])):
            seq = [r for r in runs if r["policy"] == name]
            self.assertEqual(
                len({(r["seed"], r["move"], r["launch"]) for r in seq}), 160
            )
            self.assertEqual(
                [
                    sum(int(r["passed"]) for r in seq if r["substeps"] == b)
                    for b in ("1", "2", "4")
                ],
                counts,
            )

    def test_motion(self):
        for k in MOVES:
            np.testing.assert_array_equal(reference(k)[:30], reference(0)[:30])
            for a in range(3):
                u = motion(k, a)
                np.testing.assert_array_equal(u[:30], motion(0, 0)[:30])
                np.testing.assert_array_equal(u[100:], motion(0, a)[100:])
                np.testing.assert_array_equal(u[:110], motion(k, 0)[:110])

    def test_deadlines(self):
        for platform, size in [("wrist", 17), ("body", 4)]:
            with np.load(
                ROOT / f"controls/thumb_reseat_{platform}.npz", allow_pickle=False
            ) as f:
                d = Local(f, 0)
                d.move(np.zeros(size), None)
                a = d.look(np.zeros(90))
                b = d.look(np.r_[np.zeros(90), np.full(20, np.nan)])
                self.assertEqual(a, b)
                with self.assertRaises(ValueError):
                    vote(f["move_0_request"], np.full(size, np.nan))


if __name__ == "__main__":
    unittest.main()
