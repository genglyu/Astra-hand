"""Finite-sample conflicts with equal pressure features."""

import unittest

import numpy as np
from thumb_interrupt import LAGS
from thumb_notice_alias import analyse, groups, projections


class Conflicts(unittest.TestCase):
    def test_best_deterministic_assignment_and_example(self):
        x = np.array([[1], [1], [1], [2], [2], [3]])
        stats, pair = groups(x, np.array([True, False, True, False, True, True]))
        self.assertEqual(pair, [1, 0])
        self.assertEqual(stats["mixed_keys"], 2)
        self.assertEqual(stats["repeated"], 5)
        self.assertEqual(stats["valid_in_mixed"], 3)
        self.assertEqual(stats["min_errors"], 2)
        self.assertEqual(groups(x[:0], np.zeros(0, bool))[0]["min_errors"], 0)

    def test_same_five_fields_can_hide_an_earlier_difference(self):
        p = np.array([[243, 227, 211, 195, 178, 165], [243, 231, 213, 198, 178, 165]])
        p = np.pad(p, ((0, 0), (0, 5)), mode="edge") / 1000
        x = list(projections(p, p))[5]
        np.testing.assert_array_equal(x["five"], [[243, 165, -78, -13, 165]] * 2)
        self.assertFalse(np.array_equal(x["history"][0], x["history"][1]))
        # A later change in the observations must never change an earlier key.
        q = p.copy()
        q[:, 6:] = 0
        for key, v in list(projections(q, q))[5].items():
            np.testing.assert_array_equal(v, x[key])

    def test_known_rejection_or_prior_failure_leaves_the_risk_set(self):
        a = np.full((4, len(LAGS)), 0.04)
        a[1, 3:] = 0.02
        ok = np.ones_like(a, bool)
        ok[0, 2] = False
        ok[1, 3:] = False
        ok[2, 3] = False
        rows, pairs = analyse(632, 1, np.arange(4), a, a, ok, np.zeros((*a.shape, 4)))
        at = {r["k"]: r for r in rows if r["view"] == "five"}
        self.assertEqual(at[3]["n"], 2)
        self.assertEqual(at[3]["min_errors"], 1)
        self.assertEqual(at[4]["n"], 1)
        self.assertEqual(
            [p["seed"] for p in pairs if p["k"] == 3 and p["view"] == "five"], [2, 3]
        )
        a[1, 1] = 0.04025
        with self.assertRaises(AssertionError):
            list(projections(a, np.minimum.accumulate(a, axis=1)))


if __name__ == "__main__":
    unittest.main()
