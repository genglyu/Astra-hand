"""Only first-probe descriptors may see a forecast. Real frames remain quarantined."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from desk_late import ACTOR, SENSE, prepare, specs
from pass_delay import CalibratedStream
from pass_late import CameraClock, PreviewController, confidence, preview
from pen_condition import Controller
from pen_response import infer


class LateFrames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor, cls.sense = (
            dict(np.load(p, allow_pickle=False)) for p in (ACTOR, SENSE)
        )
        cls.a = np.array([[100.0, 175.0], [260, 170]])
        cls.b = cls.a + [[1, -1], [2.0, -1]]
        cls.q = cls.actor["q0"].copy()

    def test_conservative_fit(self):
        # A partial silhouette can pass observe()'s 2-D projection checks but
        # still be unsuitable for a velocity estimate.
        p = np.zeros((6, 8))
        ends = np.zeros((2, 2))
        for residual, ids, expected in (
            (0.2, (1, 3, 4, 5), False),
            (0.2, (0, 2, 3, 5), True),
            (0.2, (0, 1, 2, 3, 4), True),
            (0.6, (0, 1, 2, 3, 4, 5), False),
        ):
            with patch(
                "pass_late.observe",
                return_value=(None, np.zeros((6, 2)), residual, ids),
            ):
                self.assertEqual(confidence(p, ends), expected)
        self.assertFalse(confidence(p, ends + np.nan))

    def test_reject_short_ambiguous_and_jumping_projections(self):
        short = self.a.copy()
        short[1] = [120, 176]
        for first, second, reason in (
            (None, self.a, "missing"),
            (self.a, np.full((2, 2), np.nan), "missing"),
            (short, short, "short"),
            (self.a, self.a + [[0, 10], [0, -10]], "orientation"),
            (self.a, self.a + [[-6, 0], [6, 0]], "scale"),
            (self.a, self.a + [0, 10], "jump"),
            (self.a - 96, self.a - 99, "edge"),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(preview(first, second), (None, reason))
        np.testing.assert_array_equal(preview(self.a, self.b)[0], 2 * self.b - self.a)

    def test_visibility_and_real_coordinates_stay_unchanged(self):
        probe = PreviewController(self.actor)
        probe.trusted = [True, True]
        shots = [self.a.copy(), self.b.copy(), None]
        with patch("pass_late.infer", wraps=infer) as model:
            probe.probe(shots, np.tile(self.q, (11, 1)), extracted=True)
        net, name, x = model.call_args.args
        self.assertIs(net, self.actor)
        self.assertEqual(name, "observe")
        np.testing.assert_array_equal(x[0, :8], np.stack(shots[:2]).ravel())
        np.testing.assert_array_equal(x[0, 8:12], (2 * self.b - self.a).ravel())
        np.testing.assert_array_equal(x[0, 16:20], (self.b - self.a).ravel())
        np.testing.assert_array_equal(x[0, 20:23], [1, 1, 0])
        self.assertIsNone(shots[2])
        self.assertEqual(probe.p, {})

    def test_refusal_matches_normal_missing_input(self):
        for frames, trust in (
            ([self.a, self.b, None], [False, True]),
            ([None, None, None], [False, False]),
            ([self.a, self.a + 16, None], [True, True]),
        ):
            probe = PreviewController(self.actor)
            probe.trusted = trust
            e = np.tile(self.q, (11, 1))
            candidate = probe.probe(frames, e, extracted=True)
            baseline = Controller(self.actor).probe(frames, e, extracted=True)
            self.assertNotEqual(probe.decision, "used")
            np.testing.assert_array_equal(candidate, baseline)

    def commands(self, mode, third):
        ctrl = CalibratedStream(self.actor, None, self.sense, "relieve", 0)
        clock = CameraClock(ctrl, mode)
        out = []
        with patch("pass_late.confidence", return_value=True):
            for t in range(121):
                if t % 40 == 0:
                    clock.receive(
                        t - 20, t, None, [self.a, self.b, third, self.a][t // 40]
                    )
                clock.before_update(t)
                action = ctrl.update(t, self.q)
                if t >= 80:
                    out.append(action.copy())
                    self.assertTrue(np.isnan(ctrl.agent.p[0]).all())
                    if t < 111:
                        self.assertNotIn(60, ctrl.frames)
                    else:
                        np.testing.assert_array_equal(ctrl.frames[60], third)
        self.assertEqual(clock.info()["visible_at_80"], [True, True, False])
        self.assertEqual(clock.info()["arrivals"], [0, 40, 111])
        self.assertEqual(
            clock.info()["decision"], "used" if mode == "preview" else "disabled"
        )
        self.assertEqual(list(ctrl.frames), [-20, 20, 60, 100])
        return np.stack(out)

    def test_future_result_cannot_modify_prior_requests(self):
        for mode in ("late", "preview"):
            a, b = (self.commands(mode, x) for x in (self.a, self.a + 36))
            np.testing.assert_array_equal(a[:31], b[:31])

    def test_original_and_independent_identities(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            prepare(root)
            legacy, _ = specs(root, "original", "late")
            self.assertEqual(legacy["selected_ids"], [81])
            self.assertTrue(legacy["moving"])
            groups = [specs(root, k, "late")[0] for k in ("even", "odd")]
            self.assertEqual(groups[0]["cases"], groups[1]["cases"])
            self.assertEqual(
                sorted(i for x in groups for i in x["selected_ids"]), list(range(32))
            )
            for cfg in groups:
                self.assertTrue(cfg["isolated_planner"])
                self.assertTrue(cfg["stop_on_confidence"])
                for i in cfg["selected_ids"]:
                    self.assertIn(i ^ 1, cfg["selected_ids"])
                    self.assertEqual(
                        cfg["cases"][i]["z"], [14, 14 if i % 2 else -14, 0.7]
                    )


if __name__ == "__main__":
    unittest.main()
