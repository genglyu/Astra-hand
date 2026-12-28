"""Fast checks for the calibrated, preloaded Wave concept. No motor interface."""

import unittest

import glove_accuracy as tracking
import mujoco as mj
import numpy as np
from glove_bus import arrivals
from glove_contact import Test, cases, prepare, simulate
from glove_export import DEST, HandTree, pack_tree, validate_tree
from glove_precision import reduce
from glove_preload import ASSISTED, FLEX, passive, preload
from glove_runtime import Servo
from glove_servo import ADAPTIVE, GUARDED
from spin import HIGH, LOW


class SpringTests(unittest.TestCase):
    def test_inverse(self):
        tree, _ = tracking.reference_model(False)
        self.assertLess(validate_tree(HandTree(pack_tree(tree)), tree, 128), 1e-10)

    def test_stale_encoders(self):
        x = arrivals(
            10,
            np.arange(5),
            np.array([2, 5, 2, 1, 3]),
            np.array([False, False, False, False, True]),
        )
        np.testing.assert_array_equal(x, [0, 0, 0, 0, 3, 3, 3, 3, 3, 3])
        z = np.zeros(22)
        servo = Servo(DEST)
        q = tracking.pose(False, True)[0]
        for _ in range(100):
            servo.tick(q + 0.05, q, q, z, z, age_s=0.080)
        np.testing.assert_array_equal(servo.control.bias, z)
        with self.assertRaises(ValueError):
            servo.tick(q, q, q, z, z, age_s=-0.005)

    def test_calibration(self):
        servo = Servo(DEST)
        np.testing.assert_array_equal(servo.control.glove.effort, preload()["Nm"])
        self.assertEqual(servo.control.g, ADAPTIVE)
        clean = Servo(DEST, "drive", release=True)
        self.assertEqual(clean.control.g, GUARDED)
        with self.assertRaises(ValueError):
            clean.reopen(np.zeros(22), elapsed_ms=4)

    def test_energy(self):
        law = preload()
        spring = passive()
        mid = 0.5 * (law["Nm"][:, :-1] + law["Nm"][:, 1:])
        average = -np.diff(law["J"], axis=1) / law["dq"]
        np.testing.assert_allclose(average, mid, atol=1e-12, rtol=1.0e-11)
        self.assertTrue(np.all(law["Ns"] >= 0.0))
        self.assertFalse(set(ASSISTED).intersection(range(5, 9)))
        positions = np.searchsorted(ASSISTED, FLEX)
        velocity = np.zeros(22)
        for angle in np.linspace(LOW, HIGH, 161):
            static = spring.torque(angle, velocity)
            self.assertGreater(static[positions].min(), 0.05)
            for scale in [-2.0, 0.1, 3.0]:
                v = np.full(22, scale)
                self.assertLess((spring.torque(angle, v) - static) @ v[ASSISTED], 0.0)
        self.assertGreater(spring.stored(LOW) - spring.stored(HIGH), 1.0)

    def test_start_clearance(self):
        # A tiny yaw at radius 22.257 mm formerly triggered a 136 mm
        # deep initial contact when the bench and bottom face coincided.
        for name, c, _ in cases("paired", 35, 134398):
            if name == "034_preload":
                _, m, d, _ = prepare(c)
                self.assertEqual(d.ncon, 0)
                self.assertAlmostEqual(m.body("gauge").mass[0], c.mass)
                return
        self.fail("missing case")

    def test_opening_feedback(self):
        for end, mode in [("work", "local"), ("edge", "drive")]:
            result, _ = tracking.simulate(tracking.Case(end=end), mode, ADAPTIVE)
            score = reduce(result)
            self.assertTrue(score["pass"], score)
            self.assertLess(score["worst_tail_abs_deg"], 0.10)
            self.assertLess(score["motor_pp_Nm"], 0.05)

    def test_no_power(self):
        for obj in ["empty", "cylinder"]:
            c = Test(
                shape=obj,
                duration=2.0,
                init="flat" if obj == "empty" else "ready",
                mode="start_off" if obj == "empty" else "cut",
            )
            info, trace = simulate(c)
            self.assertIsNone(mj.get_mjcb_passive())
            self.assertFalse(trace["tau"][c.dark : int(trace["stop"])].any())
            self.assertFalse(trace["feed"][c.dark : int(trace["stop"])].any())
            self.assertEqual(info["external"], 0.0)
            self.assertLess(info["actuator_replay_error_Nm"], 1.0e-10)
            self.assertGreater(info["min_normal_N"], 5.0)
            self.assertTrue(info["opened"])
            self.assertLess(info["reopen_tail_max_abs_deg"], 0.15)
            self.assertEqual(info["firmware_violations"], 0)
            if obj == "empty":
                self.assertTrue(info["compresses_palm"])
            else:
                self.assertTrue(info["retained"])
                self.assertGreater(info["min_opposed_x_N"], 5.0)
                self.assertEqual(info["support_peak_N"], 0.0)


if __name__ == "__main__":
    unittest.main()
