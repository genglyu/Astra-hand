"""Failure injection for the local hand boundary, including raw RGB replay."""

import argparse
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from hand import ROOT
from hand_reflex import read as reflex
from hand_stack import Damping, Executive, Feedback, LocalGate, Mission, Veto
from pass_policy import Release, Retention, Stream
from spin_camera import observe, read
from table_track import Track
from table_vision import Sight, locate, patches, stable

PROFILE = frozenset(("arm", "hand", "encoders", "rgb"))
SAMPLE = Feedback(30, 14, 9, np.zeros(4), np.zeros(4))
OBJECT = Sight(3, 0.45, 0.15, 0.6, (0, 1, 4, 5), 0.21)
EVIDENCE = ROOT / "outputs/v5/guidance/predict/roll_0_-1.npz"
if not EVIDENCE.exists():
    EVIDENCE = ROOT / "deploy/hand_edge/sensors_0.npz"


def local(*channels):
    return LocalGate(-np.ones(4), np.ones(4), np.ones(4), 9, PROFILE | set(channels))


class Boundary(unittest.TestCase):
    def test_missing_capability(self):
        g = local()
        with self.assertRaisesRegex(Veto, "missing_switches"):
            g.require({"switches"})

    def test_latched_and_invalid(self):
        for why, changed, t in [
            ("configuration_changed", {"generation": 8}, 30),
            ("invalid_timestamp", {"t": np.nan}, 30),
            ("stale_feedback", {}, 34),
            ("stale_feedback", {}, 29),
            ("invalid_encoder", {"q": np.full(4, np.nan)}, 31),
            ("invalid_encoder", {"dq": np.full(4, np.inf)}, 31),
            ("joint_layout", {"q": np.zeros(5)}, 31),
            ("joint_range", {"q": np.ones(4) * 1.04}, 31),
            ("joint_speed", {"dq": np.ones(4) * 1.02}, 32),
            ("switch_binding", {"switches": np.ones(6)}, 30),
        ]:
            with self.subTest(why=why, clock=t):
                g = local()
                with self.assertRaisesRegex(Veto, why):
                    g.frame(replace(SAMPLE, **changed), t)
                with self.assertRaisesRegex(Veto, why):
                    g.frame(SAMPLE, 30)
                with self.assertRaisesRegex(Veto, why):
                    g.reference(np.zeros(4))
                with self.assertRaisesRegex(Veto, why):
                    g.require({"rgb"})

    def test_out_of_order(self):
        for later in [SAMPLE, replace(SAMPLE, t=31), replace(SAMPLE, sequence=15)]:
            g = local()
            g.frame(SAMPLE, 30)
            with self.assertRaisesRegex(Veto, "out_of_order"):
                g.frame(later, 31)
        g = local()
        g.frame(SAMPLE, 33)
        with self.assertRaisesRegex(Veto, "backward_clock"):
            g.frame(replace(SAMPLE, t=31, sequence=15), 32)

    def test_deadline(self):
        g = local()
        g.deadline = 31
        g.frame(SAMPLE, 30)
        with self.assertRaisesRegex(Veto, "time_budget"):
            g.frame(replace(SAMPLE, t=31, sequence=15), 31)

    def test_sensor_binding(self):
        for bits in [np.full(6, 0.6), np.full(6, np.nan), np.ones(3)]:
            with self.assertRaisesRegex(Veto, "invalid_switches"):
                local("switches").frame(replace(SAMPLE, switches=bits), 30)
        with self.assertRaisesRegex(Veto, "switch_binding"):
            local("switches").frame(SAMPLE, 30)
        local("switches").frame(replace(SAMPLE, switches=np.ones(6)), 33)

    def test_reference(self):
        for bad in [np.ones(3), np.full(4, np.nan), np.ones(4) * 1.001]:
            with self.assertRaises(Veto):
                local().reference(bad)

    def test_state_machine(self):
        m = Executive(Mission(pickups=1, attempts=1))
        with self.assertRaisesRegex(Veto, "invalid_transition"):
            m.enter(0, "spin")
        m.enter(10, "seek")
        with self.assertRaisesRegex(Veto, "backward_clock"):
            m.enter(9, "approach")
        m.enter(11, "approach")
        m.enter(12, "recover")
        m.enter(13, "seek")
        with self.assertRaisesRegex(Veto, "pickup_budget"):
            m.enter(14, "approach")
        with self.assertRaises(ValueError):
            Mission(pickups=0)

    def test_sight(self):
        g = local()
        for s in [
            None,
            replace(OBJECT, t=101),
            replace(OBJECT, t=-1),
            replace(OBJECT, kept=(0, 1, 2)),
            replace(OBJECT, x=np.nan),
            replace(OBJECT, rms_mm=1.2),
            replace(OBJECT, kept=(1, 1, 5)),
        ]:
            self.assertFalse(g.sight(s, 100))
        self.assertTrue(g.sight(OBJECT, 100))
        self.assertFalse(
            stable(OBJECT, replace(OBJECT, t=45, heading=OBJECT.heading + np.pi))
        )
        self.assertFalse(stable(OBJECT, replace(OBJECT, t=4)))
        self.assertTrue(stable(OBJECT, replace(OBJECT, t=45)))

    def test_occlusion(self):
        self.assertIsNone(locate(np.zeros((6, 6)), 7))
        self.assertIsNone(observe(read(np.full((360, 480, 3), 88, np.uint8))))
        with np.load(EVIDENCE) as z:
            if "wide" in z.files:
                sample = patches(z["wide"])
            else:
                sample = patches(z["rgb"][0])
                np.testing.assert_allclose(sample, z["patches"][0])
        sight = locate(sample, 0)
        self.assertIsNotNone(sight)
        one = sample.copy()
        one[:3] = 0.0
        self.assertIsNone(locate(one, 32))
        history = Track(sight)
        self.assertEqual(history.accept(32, one, 56), 2)
        self.assertAlmostEqual(history.state[2], sight.heading)
        self.assertEqual(history.accept(31, sample, 57), 0)
        self.assertEqual(history.accept(64, sample[::-1], 88), 0)
        self.assertEqual(history.accept(72, sample, 68), 0)
        old = history.extrapolate(301, 38)
        self.assertFalse(old.valid)
        self.assertLessEqual(old.coast, 72)
        self.assertEqual(history.accept(300, one, 324), 0)
        self.assertEqual(history.accept(332, sample, 356), 1)

    def test_grip_input(self):
        with self.assertRaisesRegex(ValueError, "Four timestamped"):
            reflex({}, 360, None, 1.0, np.ones((3, 13)))
        with self.assertRaisesRegex(ValueError, "binary"):
            reflex({}, 360, None, 1.0, np.zeros((4, 13)), np.ones(3) * 0.2)

    def test_release_requires_load_and_fresh_vision(self):
        c = Release(
            np.zeros(22), np.array([0.01, -0.025, 0.145]), np.array([1.0, 0.0, 0.0])
        )
        q = np.zeros(22)
        q[[14, 19]] = [-0.056, 0.077]
        for t in range(20):
            self.assertFalse(c.update(t, q))
        p = np.zeros((6, 8))
        p[:, :2] = c.reference
        p[:, 2] = 230.0
        p[:, 6] = 13.0
        p[:, 7] = 60.0
        for t in range(20, 80):
            if t == 40:
                c.see(20, p)
            self.assertFalse(c.update(t, q))
        c.see(60, p)
        self.assertTrue(c.update(80, q))
        self.assertFalse(c.update(82, q))
        self.assertFalse(c.update(83, np.zeros(22)))
        for t in range(84, 141):
            permit = c.update(t, q)
        self.assertTrue(permit)
        self.assertFalse(c.update(141, q))
        c.see(143, p[::-1])
        self.assertFalse(c.update(164, q))

    def test_no_future_or_duplicate(self):
        s = Stream({})
        with self.assertRaisesRegex(Veto, "exposure"):
            s.image(10, 29, None)
        s.image(-20, 0, None)
        with self.assertRaisesRegex(Veto, "exposure"):
            s.image(-20, 0, None)
        s.update(0, np.zeros(22))
        for exp, now in [(-21, 1), (-18, 1), (np.nan, 1), (-19, 80), (-120, 1)]:
            with self.assertRaisesRegex(Veto, "exposure"):
                s.image(exp, now, None)
        with self.assertRaisesRegex(Veto, "projection"):
            s.image(-19, 1, np.zeros((2, 4)))
        with self.assertRaisesRegex(Veto, "turn_encoder"):
            s.update(1, np.full(22, np.nan))
        with self.assertRaisesRegex(Veto, "clock_gap"):
            s.update(3, np.zeros(22))

    def test_turn_memory_under_occlusion(self):
        actor = dict(np.load(ROOT / "models/desk_spin.npz"))
        d = np.array([14.0, -11.0, 0.68, 1.0])
        ctrl = Stream(actor, d)
        d[1] = 11.0
        px = np.zeros((2, 2))
        px[0, 0] = np.nan
        ctrl.image(60, 80, px)
        self.assertTrue(np.isnan(ctrl.frames[60]).all())
        for t in range(80, 801):
            u = ctrl.update(t, actor["q0"])
            self.assertTrue(np.isfinite(u).all())
        self.assertEqual(ctrl.start[1], -11.0)
        np.testing.assert_array_equal(ctrl.start, ctrl.estimate)

    def test_sensor_window_owns_input(self):
        ctrl = Stream({})
        xy = np.full((2, 2), 130.0)
        ctrl.image(-20, 0, xy)
        xy.fill(10.0)
        self.assertEqual(float(ctrl.frames[-20][1, 0]), 130.0)

    def test_derivative_filter_requires_alternation(self):
        active = Damping()
        for i in range(48):
            x = np.array([0.031 * i, -0.01 * (-1) ** i])
            np.testing.assert_array_equal(x, active.update(x))
        self.assertIsNone(active.since)
        for i in range(8):
            x = np.array([0.06 * (-1) ** i, 0.03])
            y = active.update(x)
        self.assertIsNotNone(active.since)
        self.assertAlmostEqual(y[0], 0.34 * x[0])
        self.assertAlmostEqual(y[1], x[1])

    def test_retained(self):
        g = Retention()
        q = np.zeros(22)
        for _ in range(40):
            g.observe(q, q, q)
        self.assertFalse(g.report()["retained"])
        u = np.zeros(22)
        u[[14, 19]] = [0.05, -0.08]
        for _ in range(40):
            g.observe(u, q, q)
        self.assertTrue(g.report()["retained"])


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pick_episode import WEIGHTS, Device, Solver

        cls.io = Device()
        cls.ik = Solver(cls.io.model)
        cls.net = dict(np.load(WEIGHTS))

    @classmethod
    def tearDownClass(cls):
        cls.io.close()

    def test_counterweight_contact(self):
        from pen_bounds import proof

        self.assertGreater(proof()["paired_contact_trials"], 0)

    def test_no_object(self):
        from pick_episode import single, trial

        r = trial(self.io, self.ik, self.net, dict(single(), empty=True))
        self.assertEqual(r["tries"], 0)
        self.assertFalse(r["success"])
        self.assertEqual(r["reason"], "no_stable_rgb")

    def test_outside(self):
        self.assertIsNone(self.ik.plan(replace(OBJECT, x=1.4)))
        self.assertTrue(self.ik.rejected["outside_table"])

    def test_abort_before_motion(self):
        from pick_episode import single, trial

        r = trial(self.io, self.ik, self.net, single(), mission=Mission(horizon_ms=25))
        self.assertEqual(r["result"], "veto")
        self.assertEqual(r["elapsed_ms"], 25)
        self.assertFalse(r["success"])

    def test_derivative(self):
        from pick_episode import single

        self.io.start(single())
        with self.assertRaisesRegex(Veto, "invalid_derivative"):
            self.io.send(self.io.current, np.nan, 0.0)
        self.assertEqual(self.io.tick, 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--world", action="store_true")
    p.add_argument("--capture", type=Path)
    opts = p.parse_args()
    if opts.capture:
        EVIDENCE = opts.capture
    groups = [Boundary, Scene] if opts.world else [Boundary]
    suite = unittest.TestSuite(
        [unittest.defaultTestLoader.loadTestsFromTestCase(group) for group in groups]
    )
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        raise SystemExit(1)
