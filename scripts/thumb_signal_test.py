"""External signal and pulse tests on development starts. No new camera context."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import thumb_relook_online as original
from thumb_defer_sim import bundle, held_target, schedule
from thumb_defer_source import CLOCKS
from thumb_relook_rust import integers, limits
from thumb_room_motion import strike
from thumb_room_sim import earlier
from thumb_signal_live import run, verify_one
from thumb_signal_motion import AMPS, ARMS, LENGTH, ZERO, Signal, correct, pulse
from thumb_signal_practice import coefficients, delays, utility
from thumb_signal_trials import INNER, eligible


def item():
    c, r = earlier("practice")[2]
    return c, np.array(json.loads(r["x"])[69:74])


class Pulse(unittest.TestCase):
    def test_boundaries_and_command_limits(self):
        lo, hi, _, step = limits()
        for w in CLOCKS:
            np.testing.assert_array_equal(held_target(550, w), schedule(550, w))
        self.assertEqual(sorted((*INNER, *CLOCKS)), list(range(21)))
        for bad in (-1, 21, 1.0, False):
            with self.assertRaises(ValueError):
                held_target(100, bad)
        with self.assertRaises(ValueError):
            pulse(tuple(AMPS * 2.01))
        for seed in range(6):
            p = tuple(
                coefficients(np.random.default_rng(seed).choice([-2, 2], len(AMPS)))
            )
            for j in range(7):
                original_target = strike(held_target(104, seed), j)
                revised = correct(original_target, p)
                np.testing.assert_array_equal(original_target[:-1039], revised[:-1039])
                np.testing.assert_array_equal(
                    original_target[-1040 + LENGTH - 1 :], revised[-1040 + LENGTH - 1 :]
                )
                np.testing.assert_array_equal(original_target[:, 6], revised[:, 6])
                z = integers(revised).astype(np.int64)
                self.assertTrue((z >= lo).all() and (z <= hi).all())
                self.assertTrue((abs(np.diff(z, axis=0)) <= step).all())

    def test_matched_schedule(self):
        group = [((i, "a", "b", sub), None) for sub in (1, 2) for i in range(5)]
        self.assertFalse(delays("punctual", group, 72).any())
        z = delays("varied", group, 72)
        for row in z.reshape(2, -1):
            self.assertEqual(sorted(row), list(CLOCKS))
        result = np.ones((2, 5, 3, 3, 10))
        self.assertTrue((utility(result) == 1.0).all())
        self.assertEqual(int(eligible({"grid": result}).sum()), 6)
        result[1, 2, 0, 2, 0] = 0
        self.assertEqual(int(eligible({"grid": result}).sum()), 5)

    def test_wait_does_not_promise_launch(self):
        c, first = item()
        rejected = []

        def missing(t):
            rejected.append(t)
            return False

        with patch.object(original, "visual", return_value=first[:4]):
            row, s, tr = run(c, "original", ZERO, missing, 0, keep=True)
        self.assertEqual(rejected, list(range(21)))
        self.assertEqual(row["status"], "no_signal")
        self.assertIsNone(row["wait"])
        self.assertEqual(row["writes"], row["r"] + 20)
        self.assertEqual(row["ok"], 0)
        self.assertIsNone(tr)
        self.assertLess(s.writes, s.launch)

    def test_compare_with_fresh_plant(self):
        c, first = item()
        params = [ZERO, tuple(AMPS * 0.15), tuple(-AMPS * 0.12)]
        a = Signal(c, first)
        rows = []
        for w in (0, 5):
            rows.append(a.compare(w, params, details=True))
        d = bundle([bundle(rows)])
        with patch.object(original, "visual", return_value=first[:4]):
            for j, idx, k in ((0, 0, 0), (1, 1, 1), (2, 1, 2)):
                arrived = []

                def external(t, cue=CLOCKS[idx], seen=arrived):
                    seen.append(t)
                    return t == cue

                delta = (0, -1, 1)[k]
                row = run(c, ARMS[j], params[j], external, delta)
                as_text = {
                    key: str(v) if v is not None else "" for key, v in row.items()
                }
                self.assertEqual(arrived, list(range(CLOCKS[idx] + 1)))
                verify_one(as_text, (c, first), d, 0, idx, j, k, params)
        # A cue never used during training exercises the one-tick hold.
        with patch.object(original, "visual", return_value=first[:4]):
            row = run(c, "varied", params[2], lambda t: t == 7, -1)
        z = a.compare(7, params)
        self.assertEqual(row["wait"], 7)
        self.assertEqual(row["ok"], z["grid"][2, 1, 0])


if __name__ == "__main__":
    unittest.main()
