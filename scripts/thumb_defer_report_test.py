"""Evidence checks on small deterministic tables, with no physical rollout."""

import unittest

import numpy as np
from thumb_defer_memory import fit, select
from thumb_defer_page import pack
from thumb_room_sim import STEPS
from thumb_signal_capability import canonical, digest, questions, record, reply
from thumb_signal_evidence import comparison, dense, normal
from thumb_signal_trials import INNER


class Evidence(unittest.TestCase):
    def test_unknown_is_never_a_measured_failure(self):
        a = np.full((4, 3, 9), np.nan)
        a[0, :, :5] = 1
        a[1, :, :5] = 0
        a[2, :, :5] = np.eye(3, 5, k=1)
        z = pack(a)
        np.testing.assert_array_equal(
            z, [63 * 4161, 32 * 4161, 34 + 36 * 64 + 40 * 4096, 0]
        )
        a[3, 0, 0] = 1
        with self.assertRaises(AssertionError):
            pack(a)

    def test_smaller_policy_leaves_aborts_untouched(self):
        table = {
            "program": np.repeat([0, 1, -1], 50),
            "x": np.zeros((150, 90)),
            "grid": np.zeros((150, 7, 3, 9)),
        }
        table["grid"][..., 1] = 1
        table["grid"][:50, 4, :, 0] = 1
        table["grid"][50:100, 4, :, 0] = 1
        table["grid"][100:, 0, :, 0] = 1
        m = fit(table)
        self.assertEqual(m["count"], [50, 50, 0, 0, 0, 0])
        self.assertEqual(m["per_return"], [4] * 6)
        self.assertEqual((m["tiny"]["width"], m["early"]["width"]), (18, 96))
        check = {"program": np.array([1, 2, -1]), "x": np.zeros((3, 90))}
        before = select(m, check)
        for choices in before.values():
            np.testing.assert_array_equal(choices, [4, 4, -1])
        check["grid"] = np.ones((3, 7, 3, 9))
        for name, choices in select(m, check).items():
            np.testing.assert_array_equal(choices, before[name])

    def test_intermediate_cues_cannot_rescue_a_failed_regular_cue(self):
        grid = np.ones((4, 5, 3, 3, 1))
        grid[[0, 2], 2, :, 0] = 0
        grid[1, 0, 2, 0] = np.nan
        inner = np.ones((2, len(INNER), 3, 3, 1))
        inner[1, 9, 0, 0] = np.nan
        inner[1, 3, 0, 1] = 0
        inner[0, 0, 1, 2] = 0
        keep, ms, step = dense({"grid": grid}, {"grid": inner})
        np.testing.assert_array_equal(
            keep, [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 1]]
        )
        self.assertEqual((ms[3, 0], step[3, 0]), (INNER[3], STEPS[1]))
        self.assertEqual((ms[1, 1], step[1, 1]), (INNER[0], STEPS[2]))
        self.assertEqual(ms[1, 2], -1)

    def test_compare_counts_starts_and_contacts_separately(self):
        a = np.zeros((2, 5), bool)
        a[0] = True
        b = ~a
        z = comparison(a, b, 2026)
        self.assertEqual((z["n"], z["cue_wins"], z["cue_losses"]), (2, 5, 5))
        self.assertEqual((z["better"], z["worse"], z["mean_pp"]), (1, 1, 0))
        self.assertEqual((z["lower"], z["upper"]), (-100, 100))
        t = np.zeros((1, 4, 3, 5))
        t[0, 0] = np.nan
        t[0, 1, :, 4] = np.nan
        t[0, 2, :, 4] = 1
        out = normal(t)
        self.assertEqual(
            (out["issued"], out["index_before"], out["same_tick"], out["index_only"]),
            (9, 3, 3, 3),
        )

    def test_a_hold_cannot_claim_downstream_results(self):
        for counts in (
            {"hold": 20, "five": 5, "dense": 1},
            {"hold": 19, "five": 7, "dense": 0},
            {"hold": 20, "five": 20, "dense": 20},
        ):
            p = record(2, "original", 20, counts, digest(b"test"), digest(b"zero"))
            for key, snap, problem in questions(p, 20, counts):
                with self.subTest(key=key):
                    decision = reply(canonical(snap))
                    self.assertEqual(decision["reasons"], [problem] if problem else [])
                    self.assertEqual(decision["plan"] is None, problem is not None)


if __name__ == "__main__":
    unittest.main()
