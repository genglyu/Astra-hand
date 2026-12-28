"""Small, deterministic tests for the pen comparison. No renderer or fit cache."""

import unittest

import mujoco as mj
import numpy as np
from glove_control import Glove
from glove_torsion import ASSISTED
from pen_lab import U0, grasp, plant
from spiral_check import samples
from spiral_drive import MODES, Bias, equipped, mechanism


class PenMechanics(unittest.TestCase):
    def test_stock_matches_no_hook(self):
        m = plant()
        x = grasp(np.random.default_rng(880), 1)[0]
        a, b = mj.MjData(m), mj.MjData(m)
        for state in (a, b):
            state.qpos[:] = x[1:30]
            state.ctrl[:] = U0
        for _ in range(100):
            mj.mj_step(m, a)
        with equipped(m, b, "stock", [-1], 88, ticks=100) as (observer,):
            for _ in range(100):
                mj.mj_step(m, b)
        self.assertFalse(observer.ff.any() or observer.passive.any())
        np.testing.assert_array_equal(a.qpos, b.qpos)
        np.testing.assert_array_equal(a.qvel, b.qvel)

    def test_per_axis_delay(self):
        table = mechanism(-1)
        x = np.random.default_rng(212).normal(0.25, 0.1, (8, 22))
        ctrl = Bias(table)
        expected = Glove(table)
        for i, s in enumerate(x):
            np.testing.assert_array_equal(
                ctrl.tick(s), -expected.torque(x[max(i - 1, 0)], None)
            )
        for j in range(22):
            a, b = Bias(table), Bias(table)
            for s in x:
                y = s.copy()
                y[j] += 0.26
                np.testing.assert_array_equal(
                    a.tick(s)[ASSISTED != j], b.tick(y)[ASSISTED != j]
                )

    def test_all_modes(self):
        m = plant()
        gains = m.actuator_biasprm.copy()
        loss = m.dof_damping.copy()
        x = grasp(np.random.default_rng(4042), 1)[0]
        raw = np.arange(100)
        for mode in MODES:
            with self.subTest(mode=mode):
                d = mj.MjData(m)
                d.qpos[:] = x[1:30]
                d.ctrl[:] = U0
                with equipped(m, d, mode, [-1], 221, ticks=100) as (layer,):
                    for _ in raw:
                        mj.mj_step(m, d)
                    self.assertTrue(np.all(-m.actuator_biasprm[:, 2] > 0))
                self.assertLess(layer.error, 1e-12)
                if layer.servo:
                    q = np.vstack([layer.pos, d.qpos[:22]])
                    np.testing.assert_array_equal(layer.y, samples(q, 221))
                self.assertFalse(d.qfrc_applied.any() or d.xfrc_applied.any())
                self.assertFalse(layer.passive[:, 5:9].any() or layer.ff[:, 5:9].any())
                self.assertIsNone(mj.get_mjcb_passive())
                np.testing.assert_array_equal(m.actuator_biasprm, gains)
                np.testing.assert_array_equal(m.dof_damping, loss)

    def test_scope(self):
        m = plant()
        d, foreign = mj.MjData(m), mj.MjData(m)
        before = m.actuator_biasprm.copy()
        loss = m.dof_damping.copy()
        with (
            self.assertRaisesRegex(RuntimeError, "abort"),
            equipped(m, d, "calibrated", [-1], 331) as (layer,),
        ):
            mj.mj_forward(m, foreign)
            self.assertEqual(layer.n, 0)
            mj.mj_step(m, d)
            raise RuntimeError("abort")
        self.assertIsNone(mj.get_mjcb_passive())
        np.testing.assert_array_equal(m.actuator_biasprm, before)
        np.testing.assert_array_equal(m.dof_damping, loss)


if __name__ == "__main__":
    unittest.main()
