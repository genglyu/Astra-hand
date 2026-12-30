"""Counterexamples and independently executed proposals on old practice starts."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import thumb_relook_online as online
from thumb_defer_sim import bundle
from thumb_room_live import digest
from thumb_room_sim import earlier
from thumb_signal_live import run as cue
from thumb_signal_motion import ZERO, Signal
from thumb_signal_trials import INNER
from thumb_slots_evidence import analyze, interval, stratify
from thumb_slots_fit import SLOTS, labels, propose, train
from thumb_slots_grid import check, missing, more
from thumb_slots_live import Appointment, run
from thumb_slots_route import PARENT, branch, replay


def fixture():
    c, r = earlier("practice")[2]
    return c, np.array(json.loads(r["x"])[69:74])


def rule():
    return {"full": {"width": 95, "forest": [[[-1, 0.25, 0.5, 0.4]]]}}


class Nomination(unittest.TestCase):
    def test_removing_the_upstream_choice_keeps_local_feedback(self):
        pair = fixture()
        baseline = Signal(*pair).compare(0, (ZERO,), details=True)
        aimed = branch(pair)
        for route in ("aim", "choose"):
            result = replay((pair, PARENT, route, -1))
            self.assertEqual(result["wait"], 0)
            self.assertEqual(result["first"], digest(pair[1]))
            self.assertEqual(result["at_r"], digest(aimed["preview"]))
            if route == "aim":
                self.assertEqual(result["method"], 1)
            expected = aimed if result["method"] else baseline
            self.assertEqual(
                (result["program"], result["finger"]), tuple(expected["picks"])
            )
            self.assertEqual(result["late"], digest(expected["late"]))
            self.assertEqual(result["ok"], expected["grid"].reshape(3, -1)[1, 0])

    def test_two_good_times_do_not_imply_the_interval(self):
        tests = np.ones((4, 21, 3), dtype=int)
        # Endpoints and middle passed, but one interior velocity did not.
        tests[0, 11, 2] = 0
        # A bad midpoint is sufficient. The other ticks are unmeasured.
        tests[1, 1:10] = -1
        tests[1, 5] = 0
        tests[2, 10] = 0
        mid, dense, first, speed = interval(
            tests, np.array([1, 0, 2, 2]), np.array([1, 1, 0, 1])
        )
        np.testing.assert_array_equal(mid, [1, 0, 0, 1])
        np.testing.assert_array_equal(dense, [0, 0, 0, 1])
        np.testing.assert_array_equal(first, [11, -1, -1, -1])
        self.assertEqual(speed[0], 1)
        tests[3, 18, 2] = -1
        with self.assertRaises(AssertionError):
            interval(tests, np.array([1, 0, 2, 2]), np.array([1, 1, 0, 1]))

    def test_forecast_ties_and_the_same_original_roles(self):
        y = np.array([1, 0, 1, 0], dtype=bool)
        stats, level = stratify(
            {"cuts": [0.1, 0.9]}, np.array([0, 0.1, 0.9, 1]), y, y, y
        )
        self.assertEqual(level.tolist(), [0, 1, 1, 2])
        self.assertEqual(stats["high"]["failed"], 1)
        m = rule()
        m.update(
            {
                "image": m["full"] | {"width": 6},
                "tiny": m["full"],
                "at_release": m["full"],
                "probability": [0.5, 0.3, 0.2],
                "fixed": 0,
                "cuts": [0.1, 0.4],
            }
        )
        g = np.ones((4, 5, 1, 3, 10))
        g[0, 0, 0, 0, 0] = 0
        g[1, 1, 0, 1, :2] = 0
        g[2, 1, 0, 0, :2] = np.nan
        d = {
            "sub": np.full(4, 2),
            "seed": np.arange(4),
            "preview": np.zeros((4, 2, 95)),
            "grid": g,
        }
        dense = np.ones((4, 21, 3), dtype=int)
        dense[:, ::5] = g[:, :, 0, :, 0] == 1
        result, rows = analyze(m, d, dense, 2)
        self.assertEqual(len(rows), 8)
        full = result["methods"]["full"]
        self.assertEqual(
            (full["new_limit"], full["lost_any"], full["unknown"]), (1, 2, 1)
        )
        self.assertEqual(
            (full["versus_fixed"]["wins"], full["versus_fixed"]["losses"]), (1, 2)
        )

    def test_only_an_available_pair_is_eligible(self):
        a = Appointment("early")
        with self.assertRaises(ValueError):
            a.now(0)
        for t, p in ((0, SLOTS[1]), (-20, (0, 20)), (-21, SLOTS[0])):
            with self.assertRaises(ValueError):
                a.register(t, p)
        a.register(-20, SLOTS[1])
        self.assertFalse(a.now(0))
        self.assertTrue(a.now(5))
        self.assertFalse(a.now(15))
        with self.assertRaises(ValueError):
            a.register(-20, SLOTS[0])
        with self.assertRaises(ValueError):
            a.now(21)

    def test_lost_middle_and_union_are_counted_once(self):
        g = np.ones((4, 5, 3, 2))
        g[0, 1, 1] = 0
        g[1, 2, 0] = np.nan
        g[2, 0, 2] = 0
        y = labels(g)
        np.testing.assert_array_equal(y, [[1, 0, 1], [0, 1, 0], [0, 1, 1], [1, 1, 1]])
        todo = missing(g, np.array([2, 1, 2, 2]), 0)
        self.assertEqual(todo.sum(1).tolist(), [8, 0, 8, 16])
        self.assertFalse(todo[0, INNER.index(1)])
        self.assertTrue(todo[0, INNER.index(19)])

    def test_small_fit_never_uses_future_records_to_propose(self):
        rng = np.random.default_rng(3)
        preview = rng.normal(size=(80, 2, 95))
        y = rng.integers(2, size=(80, 3))
        m = train(preview, y, np.repeat(np.arange(40), 2))
        self.assertEqual(m["image"]["width"], 6)
        result, score = propose(m, preview[:, 0])
        self.assertEqual(score.shape, (80, 3))
        self.assertTrue(np.isfinite(score).all())
        for i in (0, 30, 79):
            pick, early = propose(m, preview[i, 0])
            self.assertEqual(result[i], pick)
            np.testing.assert_array_equal(early, score[i])
        with self.assertRaises(ValueError):
            propose(m, preview[0, 0, :-1])

    def test_physical_response_waits_for_the_upper_choice(self):
        c, first = fixture()
        state = Signal(c, first)
        with patch.object(online, "visual", return_value=first[:4]):
            for side, ms in (("early", 5), ("late", 15), ("absent", None)):
                z = run(c, rule(), side, 0)
                self.assertEqual(z["proposal"], 1)
                self.assertEqual(z["preview"], digest(state.observations[0]))
                self.assertEqual(z["wait"], ms)
                if ms is None:
                    self.assertEqual(z["status"], "no_signal")
                    self.assertEqual(z["writes"], z["r"] + 20)
                else:
                    original = cue(c, "original", ZERO, lambda t, when=ms: t == when, 0)
                    for key in original.keys() & z.keys():
                        self.assertEqual(z[key], original[key], key)

    def test_overlapping_ticks_must_reproduce(self):
        pair = fixture()
        batch = [(pair, (1, 3))]
        part = bundle(more(batch[0]))
        d = {k: v[:1] for k, v in part.items()}
        d["history"] = np.array([1])
        state = Signal(*pair)
        points = [state.compare(t, (ZERO,), details=True) for t in (1, 2, 3)]
        inner = bundle([bundle(points)]) | {"seed": d["seed"], "sub": d["sub"]}
        self.assertEqual(check(batch, part, d, inner), 2)
        inner["grid"][0, 2, 0, 1, 0] = 7
        with self.assertRaises(AssertionError):
            check(batch, part, d, inner)


if __name__ == "__main__":
    unittest.main()
