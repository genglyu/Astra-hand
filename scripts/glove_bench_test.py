"""Regressions for the inert bench. Run with python scripts/glove_bench_test.py."""

import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np
from glove_bias191 import AXES, RATED, shifted
from glove_contact import prepare
from glove_control import Glove
from glove_mixed import mixed_hand
from glove_reference import ARMS, LOADS, SupportCheck, cases
from glove_rig import Trial, gauge, scene
from glove_shapes import OUTLINES
from spin import HIGH, LOW


class BenchTests(unittest.TestCase):
    def test_inert(self):
        for shape, grams in LOADS:
            with self.subTest(shape=shape, grams=grams):
                pieces = gauge(shape)
                self.assertGreater(len(pieces), 1)
                self.assertEqual(len({p[0] for p in pieces}), len(pieces))
                self.assertAlmostEqual(sum(p[3] for p in pieces), 1.0)
                self.assertTrue(all(p[3] > 0 for p in pieces))
                xyz = np.concatenate([1000 * p[1] + p[2] for p in pieces])
                self.assertAlmostEqual(np.ptp(xyz[:, 2]), OUTLINES[shape].length)
                m = scene(Trial(shape=shape, design="stock", mass=grams / 1000))
                item = m.body("gauge")
                self.assertEqual(
                    (m.nq, m.nv, m.nu, m.neq, m.nsensor), (29, 28, 22, 0, 0)
                )
                self.assertTrue((m.actuator_trnid[:, 0] < 22).all())
                self.assertEqual(m.jnt_type[item.jntadr[0]], mj.mjtJoint.mjJNT_FREE)
                self.assertEqual(item.jntnum[0], 1)
                self.assertAlmostEqual(item.mass[0], grams / 1000)
                self.assertTrue((item.inertia > 0).all())
                self.assertEqual(item.geomnum[0], len(pieces))
                self.assertTrue((m.geom_contype[m.geom_bodyid == item.id] != 0).all())
                self.assertAlmostEqual(np.linalg.norm(m.opt.gravity), 9.81)
                with self.assertRaises(ValueError):
                    gauge(shape, 25.0)
        with self.assertRaises(ValueError):
            Trial(shape="unknown")

    def test_same_contact_surface(self):
        grip = gauge("qbz191")[0]
        for name in OUTLINES:
            section = gauge(name)[0]
            self.assertEqual(section[0], "grip")
            for k in (1, 2):
                np.testing.assert_array_equal(section[k], grip[k])

    def test_preparation(self):
        seen = set()
        jobs = list(cases(1))
        self.assertEqual(len(jobs), len(ARMS) * len(LOADS))
        self.assertEqual(len(jobs), len({x[0] for x in jobs}))
        initial = None
        for _, _, _, m, c, _ in jobs:
            if m != "stock" or c.shape in seen:
                continue
            seen.add(c.shape)
            _, model, d, _ = prepare(c)
            if initial is None:
                initial = d.qpos.copy()
            np.testing.assert_array_equal(d.qpos, initial)
            self.assertEqual(d.ncon, 0)
            self.assertEqual(model.nmocap, 1)
            self.assertEqual(int(model.body("bench").mocapid[0]), 0)
            monitor = SupportCheck(model, 60)
            for k in range(60):
                d.ctrl[:] = initial[:22]
                mj.mj_step(model, d)
                monitor.inspect(model, d, k)
            self.assertEqual(monitor.observed.max(), 0.0)
            self.assertFalse(d.xfrc_applied.any() or d.qfrc_applied.any())
            self.assertFalse(any(w.number for w in d.warning))
        self.assertEqual(seen, set(OUTLINES))

    def test_paired_inputs(self):
        jobs = list(cases())
        self.assertEqual(len(jobs), 972)
        for start in range(0, len(jobs), len(ARMS)):
            block = jobs[start : start + len(ARMS)]
            self.assertEqual(tuple(x[3] for x in block), ARMS)
            for _, _, _, _, c, _ in block:
                self.assertEqual(
                    replace(c, system="stock", springs=False, mode="powered"),
                    block[0][4],
                )

    def test_no_cross_axis_or_stiffness_change(self):
        base = mixed_hand(0)
        self.assertIs(shifted(base, 100), base)
        self.assertEqual(len(AXES), 12)
        self.assertFalse(set(AXES).intersection(range(5, 9)))
        for x in (25, 300):
            with self.assertRaises(ValueError):
                shifted(base, x)
        for pct in (50, 150, 200, 250):
            alt = shifted(base, pct)
            np.testing.assert_allclose(
                np.diff(alt["Nm"]), np.diff(base["Nm"]), atol=1e-15
            )
            for key in ("width", "plateau", "joints", "Ns", "drag", "initial"):
                np.testing.assert_array_equal(base[key], alt[key])
            a, b = Glove(base, viscous=1.0), Glove(alt, viscous=1.0)
            rng = np.random.default_rng(987)
            for _ in range(20):
                q, v = rng.uniform(LOW, HIGH), rng.standard_normal(22)
                np.testing.assert_allclose(
                    b.torque(q, v) - a.torque(q, v),
                    RATED * (pct * 0.01 - 1.0),
                    atol=1e-14,
                )
        for j in AXES:
            a, b = Glove(alt, viscous=1.0), Glove(alt, viscous=1.0)
            for q in rng.uniform(LOW, HIGH, (12, 22)):
                q2 = q.copy()
                q2[j] = HIGH[j]
                other = a.indices != j
                np.testing.assert_array_equal(
                    a.torque(q, np.zeros(22))[other], b.torque(q2, np.zeros(22))[other]
                )


if __name__ == "__main__":
    unittest.main()
