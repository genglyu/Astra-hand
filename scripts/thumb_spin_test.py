"""Regression checks for the frozen Wave 01 spin and its momentum intervention."""

import unittest

import numpy as np
import thumb_spin as task
from thumb_trials import conditions, trial


class ThumbSpinTest(unittest.TestCase):
    def test_momentum(self):
        for sub in (1, 2, 4):
            with self.subTest(substeps=sub):
                row, base = trial(("refined", "still", 0, sub, -1), keep=True)
                self.assertEqual(row["passed"], 1)
                self.assertGreater(row["coast_deg"], 250)
                self.assertLess(row["other_peak_n"], 0.005)
                self.assertGreater(row["caught_share"], 0.95)
                for cut in (190, 260, 330):
                    stopped, path = trial(("refined", "still", 0, sub, cut), keep=True)
                    np.testing.assert_array_equal(path["ctrl"], base["ctrl"])
                    np.testing.assert_array_equal(
                        path["q"][: cut * sub + 1], base["q"][: cut * sub + 1]
                    )
                    self.assertEqual(stopped["passed"], 0)
                    if cut == 260 and sub == 1:
                        self.assertGreater(
                            base["rotation"][400] - base["rotation"][260], 160
                        )
                        self.assertLess(
                            abs(path["rotation"][400] - path["rotation"][260]), 1
                        )

    def test_paired_conditions(self):
        refined = task.commands("refined")
        selected = task.commands("selected")
        np.testing.assert_array_equal(refined[:360], selected[:360])
        self.assertFalse(np.array_equal(refined, selected))
        for seed in (621500, 621595):
            mix = conditions(seed, "mix")
            for i, group in enumerate(
                ("draft", "position", "angle", "material", "material")
            ):
                np.testing.assert_array_equal(mix[i], conditions(seed, group)[i])


if __name__ == "__main__":
    unittest.main()
