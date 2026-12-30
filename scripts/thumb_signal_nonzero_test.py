"""Secondary diagnostic tests use a 628 development start or synthetic forms."""

import unittest

import numpy as np
from thumb_defer_sim import bundle
from thumb_defer_source import CLOCKS
from thumb_signal_motion import ZERO
from thumb_signal_nonzero import comparisons, joined, runner_up, selected
from thumb_signal_practice import cases
from thumb_signal_trials import DEST, branch


class Nonzero(unittest.TestCase):
    def test_only_skip_zero_and_break_ties_by_first_index(self):
        p = np.array([[0.0], [-0.1], [0], [0.8]])
        s = np.array([4.0, 3, 5, 3])
        self.assertEqual(runner_up(p, s), 1)
        with self.assertRaises(ValueError):
            runner_up(p * 0, s)
        s[-1] = np.nan
        with self.assertRaises(ValueError):
            runner_up(p, s)

    def test_one_subject_for_each_repeat(self):
        g = np.ones((3, 5, 3, 3, 10))
        g[0, 0, 1, :, 0:2] = 0
        g[1, 2, 0, 0, 0] = 0
        g[2, 3, :, :, 0] = 0
        g[2, 3, :, :, 1:] = np.nan
        summary, rows = comparisons(g, 1)
        z = summary["paired"]["punctual_nonzero_vs_original"]
        self.assertEqual((z["n"], z["wins"], z["losses"]), (3, 1, 1))
        self.assertEqual(len(rows), 60)
        self.assertEqual((rows[0]["n"], rows[0]["losses"]), (3, 1))
        self.assertEqual(summary["arms"]["punctual_nonzero"]["limits_signals"], 1)
        self.assertEqual(summary["arms"]["original"]["veto_signals"], 1)

    def test_prefix_and_pressures_on_development_start(self):
        from thumb_defer_sim import HOLD
        from thumb_room_sim import EFFECTS, HANDOFF, STEPS
        from thumb_signal_motion import ARMS, CONTACT
        from thumb_signal_nonzero import LABELS

        params = selected(DEST)
        train, _ = cases(DEST.parent / "thumb_defer")
        work = train[:1]
        self.assertEqual(work[0][0][0] // 10000, 628)
        ref = bundle([branch((work[0], CLOCKS, [ZERO] * 3))])
        ref.update(
            clocks=CLOCKS,
            arms=ARMS,
            steps=STEPS,
            held=HOLD,
            effects=EFFECTS,
            handoff=HANDOFF,
            contact=CONTACT,
        )
        d = bundle([branch((work[0], CLOCKS, params))])
        d.update(labels=LABELS[1:], corrections=params)
        g = joined(d, ref, params, work)
        np.testing.assert_array_equal(g[:, :, 1:], d["grid"])
        d["preview"][0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            joined(d, ref, params, work)


if __name__ == "__main__":
    unittest.main()
