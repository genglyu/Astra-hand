"""Causality and image-independence checks for the frozen trial protocol."""

import sys
import unittest

import numpy as np
from recovery import RESPONSE_EXPOSURES, Supplement

Q = np.zeros(22)


def play(*, finish=920, initial=0, revision=12, repeat=False, changes=None):
    rule = Supplement(repeat=repeat, probe_valid=3)
    out = {}
    for t in range(0, finish + 1, 20):
        photo = t % 40 == 0
        args = {
            "exposure": t - 20 if photo else None,
            "finite": photo,
            "valid": photo,
            "support": 0.99,
            "reliable": True,
            "sensor_sign": 1,
            "actor_offset": initial if t < 720 else revision,
        }
        args.update((changes or {}).get(t, {}))
        out[t] = rule.update(t, Q, Q, **args)
    return rule, out


class TestSupplement(unittest.TestCase):
    def test_fresh_exposures_only(self):
        rule, signs = play()
        self.assertEqual(rule.proof, (740, 780, 820))
        self.assertEqual(rule.trigger, 840)
        self.assertFalse(any(v for t, v in signs.items() if t < 840))
        self.assertEqual(signs[840], 1)
        self.assertEqual(rule.revision_count, 16)
        self.assertEqual(len(RESPONSE_EXPOSURES), 16)

    def test_repeat_unchanged(self):
        for kw in ({"repeat": True}, {"initial": 2}, {"initial": -12}):
            rule, reports = play(**kw)
            self.assertFalse(rule.weak)
            self.assertFalse(any(reports.values()))

    def test_stale_reversed_and_interrupted(self):
        for fault in (
            {"exposure": 740},
            {"exposure": 820},
            {"valid": False},
            {"sensor_sign": 0},
            {"reliable": False},
        ):
            rule, reports = play(changes={800: fault})
            self.assertFalse(reports[840])
            self.assertEqual(rule.proof, (820, 860, 900))
            self.assertEqual(rule.trigger, 920)
        # The 20 ms interleaved angle ticks cannot provide a third image.
        _, reports = play(finish=820)
        self.assertFalse(any(reports.values()))
        _, reports = play(changes={880: {"finite": False, "valid": False}})
        self.assertEqual(reports[860], 1)
        self.assertEqual(reports[880], 0)
        self.assertEqual(reports[900], 0)

    def test_support_or_contradiction_revokes(self):
        for fault in ({"support": 0.9}, {"sensor_sign": -1}):
            rule, reports = play(changes={860: fault}, finish=1200)
            self.assertEqual(rule.revoked, 860)
            self.assertEqual(reports[840], 1)
            self.assertFalse(any(v for t, v in reports.items() if t >= 860))

    def test_response_gate(self):
        a, _ = play(
            changes={t + 20: {"finite": False} for t in RESPONSE_EXPOSURES[:12]}
        )
        self.assertEqual(a.reason, "too_few_inputs")
        b, _ = play(
            changes={t + 20: {"finite": False} for t in RESPONSE_EXPOSURES[:11]}
        )
        self.assertEqual(b.trigger, 840)
        c, _ = play(revision=5.999)
        self.assertEqual(c.reason, "small_revision")
        d, _ = play(changes={720: {"sensor_sign": -1}})
        self.assertEqual(d.reason, "opposed_revision")
        e, _ = play(changes={720: {"reliable": False}})
        self.assertEqual(e.reason, "uncertain_revision")

    def test_no_future_or_simulator_dependency(self):
        _, a = play(finish=860)
        _, b = play(finish=1200, changes={880: {"support": 0}})
        self.assertEqual(a, {t: v for t, v in b.items() if t <= 860})
        e = Supplement(repeat=False, probe_valid=1)
        kw = {
            "exposure": -20,
            "finite": True,
            "valid": True,
            "support": 1,
            "reliable": True,
            "sensor_sign": -1,
            "actor_offset": 0,
        }
        with self.assertRaises(ValueError):
            e.update(20, Q, Q, **kw)
        with self.assertRaises(ValueError):
            e.update(0, Q[:-1], Q, **kw)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("mujoco", sys.modules)


if __name__ == "__main__":
    unittest.main()
