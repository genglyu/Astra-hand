"""Forward-only reversals, veto placement and pointwise evidence checks."""

import json
import unittest

import numpy as np
from thumb_defer_sim import bundle, data, held_target
from thumb_defer_source import DEST
from thumb_interrupt import DUE, LAGS, branch, check, cohort, retrace
from thumb_interrupt_evidence import kept, last, once_lost, stats
from thumb_interrupt_live import replay, verify_one
from thumb_pause import PHOTO
from thumb_relook_grasp import H
from thumb_relook_rust import integers


class TimingChange(unittest.TestCase):
    def test_reverse_only_targets_already_sent(self):
        for d in (30, 159, 550):
            r = PHOTO + d + H
            current = integers(held_target(d, 0)).astype(np.int64)
            for k in LAGS:
                cmd = integers(retrace(d, k)).astype(np.int64)
                np.testing.assert_array_equal(current[: r + k], cmd[: r + k])
                np.testing.assert_array_equal(current[r:], cmd[r + DUE :])
                changes = np.diff(cmd[r - 1 : r + 2 * k], axis=0)
                np.testing.assert_array_equal(changes[:k], -changes[k:][::-1])
                self.assertTrue((cmd[r + 2 * k - 1 : r + DUE] == cmd[r - 1]).all())
                self.assertLessEqual(len(cmd), 2000)
            np.testing.assert_array_equal(retrace(d, 0), held_target(d, DUE))
        for k in (-1, 11, 1.0, False):
            with self.assertRaises(ValueError):
                retrace(30, k)

    def test_later_success_does_not_extend_the_consecutive_window(self):
        probe = np.array([[1, 0, 1], [0, 0, 1], [0, 0, 0], [1, 1, 1]], bool)
        np.testing.assert_array_equal(last(probe), [0, -1, -1, 2])
        np.testing.assert_array_equal(once_lost(probe), [1, 1, 0, 0])

    def test_receipt_physical_support_and_following_task(self):
        item = cohort(DEST)[0]
        c = item[0]
        d = data(DEST / "test.npz")
        index = np.flatnonzero((d["seed"] == c[0]) & (d["sub"] == c[3]))[0]
        b = bundle([branch(item)])
        check(b, [item], d)
        _, series, _, _ = stats(b, c[3])
        self.assertEqual(c[:1], (6320005,))
        self.assertEqual(series[6]["both_at_request"], 1)
        self.assertTrue(kept(b)[0, 5])
        self.assertFalse(kept(b)[0, 6])
        self.assertEqual(series[6]["nominal_stable"], 0)
        self.assertEqual(series[6]["nominal_safe"], 0)
        self.assertEqual(series[6]["restored_at_launch"], 0)
        self.assertEqual(b["first_pad"][0, 6], 13)
        self.assertEqual(b["stage"][0, 10], 0)
        for k in (None, 0, 1, 5, 6, 10):
            job = item, k, 0
            row = replay(job)
            fields = {
                key: "" if value is None else str(value) for key, value in row.items()
            }
            verify_one(job, fields, 0, b, d, index)
            if k == 6:
                self.assertEqual(row["writes"], row["r"] + 13)
                self.assertEqual(row["status"], "interrupted")
                self.assertIsNone(row["wait"])
                self.assertEqual(row["stable"], "")
            if k == 10:
                self.assertEqual(row["writes"], row["r"] + 10)
                self.assertEqual(row["status"], "decline")
                self.assertEqual(json.loads(row["trace"])[-1], [10, 1])
            if k is not None:
                for wrong in ({"writes": "0"}, {"prefix": "bad"}, {"output": "bad"}):
                    with self.assertRaises(AssertionError):
                        verify_one(job, fields | wrong, 0, b, d, index)


if __name__ == "__main__":
    unittest.main()
