"""Action boundary, causal decisions and independent replay for the handoff study."""

import unittest
from unittest.mock import patch

import numpy as np
import thumb_relook_online as source
from thumb_pause import PHOTO
from thumb_relook_actions import BANK
from thumb_relook_grasp import H
from thumb_relook_handover import controls
from thumb_relook_rust import SCALE, integers, limits
from thumb_room_compact import AT_REPLY
from thumb_room_live import LIVE, execute, verify
from thumb_room_motion import LENGTH, ZERO, adjustment, old, path, valid
from thumb_room_policy import PROFILES, compact, decide, finish
from thumb_room_search import probes, utility
from thumb_room_sim import Start, earlier


def fixture():
    """Deterministic test decisions, not the practiced model."""

    def pred(width, n, k):
        return {"width": width, "forest": [[[-1, *np.eye(n)[k].tolist()]]]}

    return {
        "profiles": PROFILES,
        "coefficients": [
            None,
            ZERO,
            probes()[10],
            probes()[3],
            probes()[11],
            probes()[13],
        ],
        "future": pred(90, 6, 3),
        "compact": pred(12, 35, 29),
        "late": [pred(269, 7, 3) for _ in range(6)],
    }


class Motion(unittest.TestCase):
    def test_all_prior_commands_are_representable(self):
        for delay in (30, 310, 550):
            for act in range(len(BANK)):
                p, j = old(act)
                self.assertTrue(valid(p))
                np.testing.assert_array_equal(
                    integers(path(delay, p, j)) / SCALE,
                    controls((0, "mix", "walk", 2, delay, delay), act),
                )

    def test_earliest_and_latest_change(self):
        q = path(310, ZERO, 3)
        launch = len(q) - 1040
        self.assertEqual(launch, PHOTO + 310 + H + 120)
        lo, hi, initial, step = limits()
        for p in probes():
            v = path(310, p, 0)
            np.testing.assert_array_equal(q[: launch - LENGTH], v[: launch - LENGTH])
            np.testing.assert_array_equal(
                q[launch - LENGTH : launch, 5:], v[launch - LENGTH : launch, 5:]
            )
            np.testing.assert_array_equal(q[launch + 33 :], v[launch + 33 :])
            np.testing.assert_array_equal(q[launch:, :6], v[launch:, :6])
            np.testing.assert_array_equal(q[launch:, 7:], v[launch:, 7:])
            u = integers(v).astype(np.int64)
            self.assertTrue((u[0] == initial).all())
            self.assertTrue(((u >= lo) & (u <= hi)).all())
            self.assertTrue((np.abs(np.diff(u, axis=0)) <= step).all())

    def test_invalid_reference_rejected(self):
        for p in [(1,), (np.inf,) * 15, (55.0,) * 15]:
            with self.assertRaises(ValueError):
                adjustment(p)
        self.assertFalse(valid(tuple(-40 * np.eye(15)[1])))
        with self.assertRaises(ValueError):
            path(310, ZERO, 7)
        with self.assertRaises(ValueError):
            old(16)

    def test_geometry_ignores_future_and_common_strike_requires_all_speeds(self):
        h = np.ones((1, 2, 20))
        g = np.ones((1, 2, 3, 3, 10))
        # Both recover, and each of three velocities has two strikes in either case.
        # Only the first preparation leaves a common strike.
        g[0, 0, 2, :, 0] = 0
        g[0, 1, :, :, 0] = 1 - np.eye(3)
        self.assertEqual(*utility(h, None)[0])
        self.assertGreater(*utility(h, g)[0])
        g[0, 0, 0, 1, 1] = 0
        self.assertLess(*utility(h, g)[0])

    def test_observation_contract(self):
        m = fixture()
        x = np.arange(90, dtype=float)
        self.assertEqual(decide(m, "options", x), (3, None))
        self.assertEqual(finish(m, 3, x, np.zeros(179)), 3)
        y = x.copy()
        y[74:] = np.nan
        np.testing.assert_array_equal(compact(x), compact(y))
        self.assertEqual(decide(m, "compact", y), (5, 1))
        with self.assertRaises(ValueError):
            decide(m, "options", y)
        with self.assertRaises(ValueError):
            finish(m, 3, x, np.zeros(178))
        with self.assertRaises(ValueError):
            decide(m, "oracle", x)

    def test_same_history_for_all_strikes_and_perturbations(self):
        c, r = earlier("practice")[2]
        self.assertEqual(c[0], 6240053)
        s = Start(c, r)
        h, x, g = s.grid(s.old_params)
        self.assertEqual(h[0], 1)
        self.assertEqual(g[3, :, 0].tolist(), [1, 1, 1])
        self.assertEqual(g[4, :, 0].tolist(), [1, 1, 0])
        z = s.f.s[: s.launch * s.sub].copy()
        for j in (0, 6):
            s.run(j, -0.25)
            np.testing.assert_array_equal(z, s.f.s[: s.launch * s.sub])
            np.testing.assert_array_equal(x, s.late)
        s.handoff(probes()[13])
        q, xx, gg = s.grid(s.old_params)
        np.testing.assert_array_equal(h, q)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(g, gg)

    def test_rust_causal_boundary(self):
        c, r = earlier("practice")[-1]
        m = fixture()
        p = Start(c, r)
        # Recorded visual observation only for this unit test. Live runs re-expose.
        with patch.object(source, "visual", return_value=p.x[-21:-17]) as camera:
            for method in LIVE:
                row, s = execute(c, m, method, -1)
                if method == "compact":
                    np.testing.assert_array_equal(
                        s.snapshot, compact(s.x)[list(AT_REPLY)]
                    )
                else:
                    self.assertIsNone(s.snapshot)
                prog, finger = s.program, s.finger
                params = m["coefficients"][prog] if prog else p.old_params
                h = p.handoff(params)
                effects = p.run(finger, -1)
                job = (None, c, method, -1)
                expected = (r, prog, finger, p.x, p.late, h, effects)
                verify(job, expected, {k: str(v) for k, v in row.items()}, s.x, s.late)
                np.testing.assert_array_equal(s.output[: s.writes], p.options[finger])
        self.assertEqual(camera.call_count, len(LIVE))


if __name__ == "__main__":
    unittest.main()
