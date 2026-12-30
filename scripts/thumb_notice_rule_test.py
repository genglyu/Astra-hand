"""Test the cut points and the history required by the reduced rule."""

import json
import unittest
from itertools import product

from thumb_defer_source import DEST
from thumb_notice import FILE
from thumb_notice_rule import Notice, _accept
from thumb_notice_verify import covers, partitions, witness


class CompactRule(unittest.TestCase):
    def test_frozen_cells_and_ambiguous_split(self):
        results = covers(json.loads((DEST / FILE).read_text()))
        self.assertEqual(sum(d["feasible"] for d in results), 486)
        with self.assertRaises(ValueError):
            list(partitions([[[1, 0.0, 2], [-1, 0.0], [-1, 1.0]]], 5))

    def test_interval_intersection(self):
        # Small synthetic volumes with independent positive and negative differences.
        for aa, cc, ee, gg, floor in product(
            range(3), range(3), (-2, 0, 2), (-2, 0, 2), range(3)
        ):
            box = (
                (aa, aa + 1),
                (cc, cc + 1),
                (ee, ee + 1),
                (gg, gg + 1),
                (floor, floor + 1),
            )
            feasible = any(
                min(a, b, p) >= floor
                and ee <= b - a <= ee + 1
                and gg <= b - p <= gg + 1
                for a, b, p in product((aa, aa + 1), (cc, cc + 1), range(6))
            )
            self.assertEqual(witness(box) is not None, feasible)

    def test_latch_and_integer_thresholds(self):
        rule = Notice(380)
        self.assertEqual(
            [
                rule.feed(k, v)
                for k, v in enumerate(
                    (380, 365, 330, 305, 300, 282, 259, 300, 300, 310, 320)
                )
            ],
            [True] * 7 + [False] * 4,
        )
        self.assertTrue(_accept(5, 268, 190, 185, 171))
        self.assertFalse(_accept(5, 267, 190, 184, 171))
        self.assertFalse(_accept(5, 268, 190, 186, 171))
        self.assertTrue(_accept(5, 268, 190, 186, 174))
        self.assertTrue(_accept(6, 340, 270, 250, 210))
        self.assertFalse(_accept(6, 340, 265, 250, 210))
        self.assertTrue(_accept(6, 340, 255, 241, 185))
        self.assertFalse(_accept(6, 340, 255, 241, 184))
        stopped = Notice(20)
        self.assertFalse(stopped.feed(0, 300))
        self.assertFalse(stopped.feed(1, 400))

    def test_do_not_fill_a_gap_with_a_later_measurement(self):
        for bad in (-1, 20001, 0.2, True, None):
            self.assertIsNone(Notice(bad).feed(0, 210))
            self.assertIsNone(Notice(100).feed(0, bad))
        self.assertIsNone(Notice(270).feed(0, 250))
        for k in (-1, False, 1, 2, 3):
            self.assertIsNone(Notice(200).feed(k, 220))
        z = Notice(201)
        self.assertTrue(z.feed(0, 210))
        self.assertIsNone(z.feed(0, 210))
        self.assertIsNone(z.feed(1, 206))


if __name__ == "__main__":
    unittest.main()
