"""Check measurement injection, causal timing, and the stored matched trials."""

import unittest
from copy import copy
from unittest.mock import patch

import mujoco as mj
import numpy as np
from thumb_attention_stats import read
from thumb_timing import ACTIONS, DECISION, MODEL, TIMES, Timed, history
from thumb_timing_data import cases, targets
from thumb_timing_live import run
from thumb_timing_servo import Servo
from thumb_timing_stats import random_budget, report
from thumb_trials import reset, template

ARCHIVE = MODEL.parents[1] / "reports/pen/thumb_timing"


class TimingTest(unittest.TestCase):
    def test_position_force(self):
        for inner in (False, True):
            m = copy(template())
            d, _ = reset(m, "light", 2100000, 1)
            q = d.qpos.copy()
            d.ctrl[:] = q[:22]
            d.qvel[:] = 0
            servo = Servo(2100000, "both", inner)
            servo(0, m, d)
            np.testing.assert_array_equal(q, d.qpos)
            mj.mj_forward(m, d)
            sensed = servo.encoder[0] * 1e-6
            expected = m.actuator_gainprm[:, 0] * (d.ctrl - sensed)
            self.assertGreater(np.linalg.norm(expected), 0)
            np.testing.assert_allclose(
                d.actuator_force, expected if inner else 0, atol=1e-12
            )

    def test_prefix(self):
        for a in (*ACTIONS, 0):
            np.testing.assert_array_equal(targets(1)[:DECISION], targets(a)[:DECISION])
        q = np.ones((1, DECISION + 1, 13), dtype=np.int32)
        for t in TIMES:
            other = q.copy()
            other[:, t + 1 :] = 123456
            np.testing.assert_array_equal(history(q, t), history(other, t))
        self.assertTrue(
            {c[1] for c in cases("dev")}.isdisjoint(c[1] for c in cases("test"))
        )

    def test_one_frame(self):
        with patch("thumb_timing.look", return_value=True):
            policy = Timed()
            self.assertEqual(
                [t for t in range(DECISION + 1) if policy.sample(t, np.zeros(22))],
                [TIMES[0]],
            )
            with self.assertRaises(ValueError):
                policy.update(TIMES[0] + 9, object())
            with patch("thumb_timing.features", return_value=None):
                policy.update(TIMES[0] + 10, object())
            self.assertEqual(
                policy.update(DECISION, None), Timed(force=-1).update(DECISION, None)
            )

    def test_archive(self):
        self.assertEqual(
            [{k: str(v) for k, v in r.items()} for r in report(ARCHIVE)],
            read(ARCHIVE / "summary.csv"),
        )
        self.assertAlmostEqual(random_budget(ARCHIVE), 529.8541666667)

    def test_live(self):
        records = read(ARCHIVE / "live.csv") + read(ARCHIVE / "controls.csv")
        seen = set()
        for r in records:
            key = (r["policy"], r["shot"])
            if key in seen:
                continue
            seen.add(key)
            case = (r["group"], int(r["seed"]), int(r["substeps"]), r["mode"])
            actual = run(case, r["policy"])
            self.assertEqual(
                {k: str(v) if v is not None else "" for k, v in actual.items()}, r
            )
        self.assertEqual({s for p, s in seen if p == "timed"}, {"350", "360", "-1"})


if __name__ == "__main__":
    unittest.main()
