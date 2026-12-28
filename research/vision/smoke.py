"""Sensor-only CI check. Run python -B research/vision/smoke.py with NumPy."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from calibrated import RGBTracker, calibrated_model, gain
from observer import (
    LEADS,
    STEP,
    STEPS,
    TIME,
    Tracker,
    accepted,
    gate,
    permission,
    replay,
)


class TestObserver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.params = calibrated_model()  # verifies weights SHA-256
        m = cls.model
        cls.q = m["base_q"][None, :, :9].copy()
        cls.u = cls.q + m["base_q"][None, :, 18:]
        cls.u[:, 0] = cls.q[:, 0]
        cls.px = m["base_px"][None, ::2].copy()
        cls.repeat = np.array([False])

    def test_parameters(self):
        self.assertEqual(self.model["wh"].shape, (96, 288))
        self.assertEqual(self.model["wo"].shape, (96, 32))
        self.assertTrue(all(np.isfinite(v).all() for v in self.model.values()))
        g = np.asarray(self.params["gain"])
        self.assertEqual(g.shape, (2, 3, 3, 2))
        self.assertTrue(np.all(np.isfinite(g) & (g > 0)))
        self.assertTrue(0 < self.model["accept"] <= 1)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("mujoco", sys.modules)

    def test_uncertain_direction(self):
        p = self.px[0, 0].copy()
        self.assertTrue(gate(p))
        np.testing.assert_array_equal(accepted(p), p)
        for bad in (
            p[[2, 3, 0, 1]],
            [*p[:2], np.nan, np.nan],
            [np.inf, *p[1:]],
            [*p[:2], *p[:2]],
            [-1, *p[1:]],
            np.zeros(4),
        ):
            self.assertTrue(np.isnan(accepted(bad)).all())

    def test_occlusion_and_missing_equivalent(self):
        px = self.px.copy()
        first, last = 4, 12
        gap = px.copy()
        gap[:, first:last] = np.nan
        one = px.copy()
        one[:, first:last, 2:] = np.nan
        swapped = px.copy()
        swapped[:, first:last] = px[:, first:last][:, :, [2, 3, 0, 1]]
        truth = replay(self.model, self.q, self.u, gap, self.repeat)
        for sample in (one, swapped):
            y = replay(self.model, self.q, self.u, sample, self.repeat)
            for k, value in truth.items():
                np.testing.assert_array_equal(value, y[k])
        self.assertFalse(truth["valid"][0, 2 * first : 2 * last].any())
        self.assertGreater(truth["age"][0, 2 * last - 1], 260)
        self.assertEqual(truth["age"][0, 2 * last], 20)

    def test_future_changes_cannot_affect_prefix(self):
        past = 63
        y = replay(self.model, self.q, self.u, self.px, self.repeat)
        q, u, px = self.q.copy(), self.u.copy(), self.px.copy()
        q[:, past + 1 :] += 0.4
        u[:, past + 1 :] -= 0.4
        px[:, (past + 1) // 2 :] = np.nan
        other = replay(self.model, q, u, px, self.repeat)
        for k, value in y.items():
            np.testing.assert_array_equal(value[:, : past + 1], other[k][:, : past + 1])
        self.assertFalse(np.array_equal(y["pose"], other["pose"]))

    def test_no_brake_evidence(self):
        for start in (0, 67):
            px = self.px.copy()
            px[:, start:] = np.nan
            y = replay(self.model, self.q, self.u, px, self.repeat)
            self.assertTrue(np.isfinite(y["pose"]).all())
            self.assertFalse(
                permission(self.model, y, self.q, self.u)["approved"].any()
            )

    def test_clock_and_dimensions(self):
        t = Tracker(self.model)
        a = self.q[0, 0]
        for kw in ({"exposure": 0}, {"exposure": -20, "px": np.ones(4)}):
            with self.assertRaises(ValueError):
                t.update(0, a, None, **kw)
        with self.assertRaises(ValueError):
            t.update(0, np.full(9, np.nan), None)
        t.update(0, a, None)
        for bad in (0, 40):
            with self.assertRaises(ValueError):
                t.update(bad, a, a)
        with self.assertRaises(ValueError):
            t.update(20, a, a, exposure=0)
        with self.assertRaises(ValueError):
            t.report()

    def test_stream_equals_batch(self):
        px = self.px.copy()
        px[:, 14:20] = np.nan
        y = replay(self.model, self.q, self.u, px, self.repeat)
        corrected = y["width"] * gain(self.params, TIME * STEP, y["age"])
        t = RGBTracker(self.model, self.params)
        for i in range(STEPS):
            now = i * STEP
            image = (
                {}
                if i % 2
                else {"exposure": now - 20, "px": px[0, i // 2].reshape(2, 2)}
            )
            result = t.update(now, self.q[0, i], self.u[0, i], **image)
            self.assertEqual(
                list(result), [h for h in LEADS if now + h <= STEPS * STEP]
            )
            for j, (pose, width) in enumerate(result.values()):
                np.testing.assert_allclose(pose, y["pose"][0, i, j], atol=3e-4)
                np.testing.assert_allclose(width, corrected[0, i, j], atol=3e-4)
        info = t.report()
        self.assertEqual(
            info["approved"],
            bool(permission(self.model, y, self.q, self.u)["approved"][0]),
        )
        json.dumps(info, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
