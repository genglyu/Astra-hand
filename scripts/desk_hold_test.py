"""Test a delayed measurement against the same real, unshifted sensor stream."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from desk_hold import check_window, prepare, spec
from desk_late import ACTOR, SENSE
from pass_delay import CalibratedStream
from pass_hold import HoldClock
from pass_policy import MEASURE


class RealWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor, cls.observer = (
            dict(np.load(f, allow_pickle=False)) for f in (ACTOR, SENSE)
        )
        cls.pose = cls.actor["rest_px"].reshape(2, 2)

    def stream(self):
        return CalibratedStream(self.actor, None, self.observer, "relieve", 0)

    def run_window(self, *, inject=True, third=True):
        ctrl = self.stream()
        clock = HoldClock(ctrl, self.actor, self.observer, ("relieve", 0), inject)
        commands = []
        samples = []
        for t in range(161):
            if t % 40 == 0:
                ends = self.pose + t * 0.001
                if t == 80 and not third:
                    ends[:] = np.nan
                clock.receive(t - 20, t, None, ends)
            clock.before_update(t)
            q = self.actor["q0"] + 0.000001 * t
            samples.append(q.copy())
            action = clock.update(t, q)
            if action is not None:
                commands.append((t, action.copy()))
            if inject and t == 110:
                self.assertNotIn(20, clock.window.active.frames)
                self.assertIsNone(clock.window.active.agent.d)
            if inject and t == 111:
                self.assertIn(20, clock.window.active.frames)
                self.assertIsNone(clock.window.active.agent.d)
        return clock, commands, samples

    def test_delayed_only_one_real_window_runs(self):
        clock, commands, angles = self.run_window()
        self.assertEqual(commands[0][0], 120)
        report = clock.info()
        self.assertEqual(report["visible_at_80"], [True, True, False])
        check_window({"probe_ms": 120, "probe_valid": 3, "probe_timing": report})
        ctrl = clock.window.active
        self.assertEqual(list(ctrl.frames), [-20, 20, 60, 100])
        self.assertEqual(clock.window.primary.agent.blocks, [])
        self.assertIsNone(clock.window.primary.agent.d)
        for t in MEASURE:
            np.testing.assert_array_equal(ctrl.angles[t], angles[t + 40])
        reference = self.stream()
        expected = []
        for rel in range(121):
            if rel % 40 == 0:
                reference.image(rel - 20, rel, self.pose + (rel + 40) * 0.001)
            cmd = reference.update(rel, angles[rel + 40])
            if cmd is not None:
                expected.append(cmd.copy())
        np.testing.assert_array_equal(ctrl.start, reference.start)
        np.testing.assert_array_equal(expected, [a for _, a in commands])

    def test_on_time_negative_fit_does_not_trigger_wait(self):
        clock, commands, _ = self.run_window(inject=False, third=False)
        self.assertEqual(commands[0][0], 80)
        self.assertEqual(clock.info()["wait_ms"], 0)
        self.assertEqual(clock.info()["visible_at_80"], [True, True, False])

    def test_late_unreadable_frame_not_fabricated(self):
        clock, commands, _ = self.run_window(third=False)
        self.assertEqual(commands[0][0], 120)
        self.assertEqual(clock.info()["selected_valid"], [True, False, True])
        self.assertTrue(np.isnan(clock.window.active.frames[20]).all())

    def test_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare(root)
            x, f = spec(root, "diagnostic", "hold")
            self.assertEqual(len(x["cases"]), 32)
            self.assertEqual(f.probe_timing, "hold")
            y = [spec(root, "independent", m)[0] for m in ("ontime", "late", "hold")]
            self.assertEqual([v["wait_ms"] for v in y], [0, 0, 40])
            self.assertTrue(all(v["cases"] == y[0]["cases"] for v in y))
            self.assertEqual(len(y[0]["cases"]), 24)


if __name__ == "__main__":
    unittest.main()
