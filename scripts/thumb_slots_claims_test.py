"""A discrete offer is not an interval. A hidden disturbance cannot choose a move."""

import unittest

from thumb_slots_claims import combine, review


class Claims(unittest.TestCase):
    def test_unmeasured_and_failed_interiors(self):
        rows = [
            {"ms": t, "options": [1, 1, result], "aim": [1, 1, result]}
            for t, result in ((0, 1), (2, 0), (3, 1))
        ]
        self.assertEqual(review(rows, "options", [0, 3]), "pass")
        self.assertEqual(review(rows, "options", [0, 1, 3]), "unknown")
        self.assertEqual(review(rows, "options", [0, 1, 2, 3]), "fail")
        self.assertEqual(combine(["unknown", "pass"], False), "pass")
        self.assertEqual(combine(["unknown", "fail"], False), "unknown")

    def test_same_results_different_order(self):
        rows = [
            {"ms": 0, "options": [1, 1, 1], "aim": [1, 0, 1]},
            {"ms": 1, "options": [0, 0, 0], "aim": [1, 1, 1]},
            {"ms": 2, "options": [0, 1, 0], "aim": [1, 0, 1]},
        ]
        self.assertEqual(review(rows, "before_cue", [0, 1]), "fail")
        self.assertEqual(review(rows, "after_cue", [0, 1]), "pass")
        self.assertEqual(review(rows, "after_cue", [2]), "fail")
        self.assertEqual(review(rows, "after_disturbance", [2]), "pass")

    def test_no_implicit_success_from_missing_rows_or_ambiguous_slots(self):
        self.assertEqual(review([], "after_cue", [1]), "unknown")
        for times in ([], [0, 0], [-3], [False], [1.0]):
            with self.assertRaises(ValueError):
                review([], "options", times)
        row = {"ms": 0, "options": [1, 1, 1], "aim": [1, 1, 1]}
        with self.assertRaises(ValueError):
            review([row, row], "options", [0])
        with self.assertRaises(ValueError):
            review([row | {"aim": [True, 0, 1]}], "aim", [0])


if __name__ == "__main__":
    unittest.main()
