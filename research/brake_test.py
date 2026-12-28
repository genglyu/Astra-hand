"""Deterministic tests of local differentiation and invalid sample handling."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy/hand_edge"))
from encoder_brake import AngleBrake, guarded, terminal_guard


class BrakeTests(unittest.TestCase):
    def test_constant_slope(self):
        for n in (2, 5, 11, 21):
            c = AngleBrake(n)
            slope = np.linspace(-0.05, 0.15, 22)
            q = np.zeros(22)
            press = np.zeros(22)
            press[[14, 19]] = [0.04, -0.06]
            for t in range(40 + n - 1):
                if t == 40 + n - 2:
                    with self.assertRaises(ValueError):
                        c.report()
                q[:] = 0.28 + slope * (0.001 * t)
                speed = c.observe(117 + t, q + press, q)
                if t < n - 1:
                    self.assertIsNone(speed)
                else:
                    np.testing.assert_allclose(speed, slope, rtol=0, atol=1e-10)
            r = c.report()
            np.testing.assert_allclose(r["brake_load_mrad"], [40, 60])
            self.assertAlmostEqual(r["brake_speed"], 0.15)
            self.assertTrue(r["retained"])

    def test_speed_veto(self):
        for speed in (0.22, 0.37, -0.64):
            c = AngleBrake()
            for k in range(60):
                measured = np.zeros(22)
                measured[21] = speed * k / 1000
                wanted = measured.copy()
                wanted[[14, 19]] = [0.07, -0.06]
                c.observe(k, wanted, measured)
            self.assertEqual(c.report()["retained"], abs(speed) < 0.28)

    def test_bad_input_stays_invalid(self):
        for ts, bad in (
            (41, np.zeros(22)),
            (44, np.zeros(22)),
            (42, np.zeros(21)),
            (42, np.full(22, np.nan)),
            (42, np.full(22, np.inf)),
        ):
            c = AngleBrake()
            good = np.zeros(22)
            c.observe(41, good, good)
            with self.assertRaises(ValueError):
                c.observe(ts, good, bad)
            with self.assertRaises(ValueError):
                c.observe(42, good, good)
            with self.assertRaises(ValueError):
                c.report()

    def test_three_way_signal(self):
        ok = {"brake_load_mrad": [45, 55]}
        for rate, output in (
            (0.13, "keep"),
            (0.246, "uncertain"),
            (0.29, "uncertain"),
            (0.4, "reject"),
        ):
            self.assertEqual(guarded({**ok, "brake_speed": rate}), output)
        self.assertEqual(
            guarded({"brake_load_mrad": [4, 40], "brake_speed": 0.12}), "reject"
        )
        for rate in (-0.12, np.inf, np.nan):
            with self.assertRaises(ValueError):
                guarded({**ok, "brake_speed": rate})

    def test_terminal(self):
        rate = np.zeros(22)
        rate[:13] = 10.0
        x = {"brake_load_mrad": [40, 50], "brake_speed": 0.09}
        self.assertEqual(terminal_guard(x, rate), "keep")
        rate[17] = -0.24
        self.assertEqual(terminal_guard(x, rate), "uncertain")
        for original, verdict in ((0.25, "uncertain"), (0.48, "reject")):
            self.assertEqual(
                terminal_guard({**x, "brake_speed": original}, np.zeros(22)), verdict
            )
        rate[20] = np.nan
        with self.assertRaises(ValueError):
            terminal_guard(x, rate)

    def test_bad_width(self):
        for n in (True, 0, 1, 11.0, 22):
            with self.assertRaises(ValueError):
                AngleBrake(n)


if __name__ == "__main__":
    unittest.main()
