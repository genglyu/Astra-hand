"""Clock, counterfactual, feedback, and Rust tests. The tests require no GPU."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import thumb_relook_online as original
from thumb_defer_compare import NONE, forecast, rulebook, settings
from thumb_defer_fit import fold_ids, threshold
from thumb_defer_folds import partitions
from thumb_defer_live import run
from thumb_defer_policy import (
    EARLY,
    Response,
    Review,
    Setting,
    Supervisor,
    choose,
    score,
)
from thumb_defer_sim import Held, data, evidence, schedule, signals, support
from thumb_defer_source import BASE, CLOCKS, COUNT, ROOM, cases
from thumb_defer_transfer import PHASES, phased
from thumb_pause import PHOTO
from thumb_relook_grasp import H, regrip
from thumb_relook_return import UNIVERSAL
from thumb_room_policy import frozen, parameters
from thumb_room_sim import EFFECTS, earlier


def model():
    """Prefer longer holds with normal feedback. Change immediately on an image."""

    def tree(width, values):
        return {"width": width, "forest": [[[-1, *values]]]}

    local = [tree(95, np.arange(10 - 2 * k)) for k in range(5)]
    visual = [tree(103, -np.arange(10 - 2 * k)) for k in range(5)]
    ask = {g: {"model": tree(95, [1.0]), "above": 0.0} for g in ("gain", "risk")}
    return {"local": local, "view": visual, "ask": {str(t): ask for t in (EARLY, 0)}}


class Decision(unittest.TestCase):
    def test_paired_exclusion_masks(self):
        old = data(ROOM / "practice.npz")
        seeds = old["seed"]
        fold, masks = partitions(seeds)
        np.testing.assert_array_equal(masks.sum(1), [570] * 5)
        for k in range(5):
            self.assertTrue(masks[(k + 1) % 5, fold == k].all())
            self.assertFalse(masks[k, fold == k].any())
            self.assertFalse(set(seeds[masks[k]]) & set(seeds[~masks[k]]))

    def test_commands_and_budget(self):
        for delay in (30, 205, 550):
            original = regrip(delay, UNIVERSAL)
            r = PHOTO + delay + H
            for w in CLOCKS:
                z = schedule(delay, w)
                self.assertLessEqual(len(z), 2000)
                np.testing.assert_array_equal(z[:r], original[:r])
                np.testing.assert_array_equal(z[r + w :], original[r:])
                self.assertTrue((z[r : r + w] == z[r - 1]).all())
        self.assertEqual(len(schedule(550, 20)), 2000)
        for arg in ((550, 25), (551, 20)):
            with self.assertRaises(ValueError):
                schedule(*arg)

    def test_pairing_and_calibration(self):
        work = list(cases(1))
        self.assertEqual([c[0] for c in work], list(range(BASE, BASE + COUNT)))
        self.assertEqual(
            [x[:3] + x[4:] for x in work], [x[:3] + x[4:] for x in cases(4)]
        )
        self.assertEqual(threshold(np.array([-1.0, -0.5, 0.0, 0.1, 0.1])), 0.1)
        self.assertEqual(threshold(np.full(6, -0.1)), 0)
        self.assertEqual(threshold(np.arange(696)), 556)
        a = fold_ids(np.tile(np.arange(134), 3)).reshape(3, -1)
        self.assertTrue(np.all(a == a[0]))

    def test_window_is_physical_and_strict(self):
        c = np.zeros((11, 3))
        f = np.full((10, 2), 0.1)
        self.assertEqual(support(c, f)[2], 1)
        f[4, 1] = 0.005
        self.assertEqual(support(c, f)[2], 0)
        f[4, 1] = 0.2
        c[5] = [0.0008, 0.0008, 0]
        self.assertEqual(support(c, f)[2], 0)
        with self.assertRaises(ValueError):
            support(c[1:], f)

    def test_receipt_is_not_retroactive(self):
        m = model()
        a = Review(m, Setting(gate="all"), 44)
        self.assertTrue(a.trigger(-20, None))
        self.assertFalse(a.receive(-1, Response(45, -1, True)))
        self.assertFalse(a.receive(-1, Response(44, 0, True)))
        self.assertTrue(a.receive(0, Response(44, 0, False)))
        self.assertFalse(a.receive(0, Response(44, 0, True)))
        self.assertIsNone(a.decide(0, np.zeros(95)))
        self.assertFalse(a.receive(4, Response(44, 4, True)))
        self.assertEqual(a.decide(5, np.zeros(95)), 1)
        self.assertFalse(a.receive(5, Response(44, 5, True)))
        with self.assertRaises(ValueError):
            a.decide(10, np.zeros(95))
        b = Review(m, Setting(gate="all"), 45)
        b.trigger(-20, None)
        self.assertIsNone(b.decide(0, np.zeros(95)))
        self.assertFalse(b.receive(0, Response(45, 0, True)))
        self.assertFalse(b.receive(6, Response(45, 6, True)))
        with self.assertRaises(ValueError):
            b.decide(5, np.zeros(95))

    def test_camera_needs_time_and_evidence(self):
        x = np.zeros(95)
        a = Review(model(), Setting(gate="off", cap=20, camera=True), 1)
        with self.assertRaises(ValueError):
            score(a.model, 5, x, np.zeros(4))
        self.assertEqual(a.decide(0, x), None)
        self.assertTrue(a.captured)
        self.assertIsNone(a.decide(5, x))
        self.assertEqual(a.decide(10, x, np.zeros(4)), 0)
        self.assertTrue(a.seen)
        self.assertEqual(choose(np.zeros((3, 2)), 10, 20), 4)
        with self.assertRaises(ValueError):
            choose(np.zeros((3, 2)), 10, 5)
        with self.assertRaises(ValueError):
            Setting(ask_at=-20, read_at=0)

    def test_clock_matches_separate_replay(self):
        m = model()
        d = {
            "seed": np.arange(3),
            "signal": np.zeros((3, 6, 95)),
            "hold": np.ones((3, 5, 7)),
        }
        d["hold"][:, :, 6] = CLOCKS
        # A pad veto at +3 and one at +8, before the next scheduled decision.
        for i, k, stop in ((1, 1, 3), (2, 2, 8)):
            d["hold"][i, k:, 0] = 0.02
            d["hold"][i, k:, 6] = stop
        v = {"extra": np.zeros((3, 4))}
        pred = forecast(m, d, v)
        for name, (s, lag, permit) in settings().items():
            plan = rulebook(d, pred, s, lag, permit)
            for i, stop in enumerate((30, 3, 8)):
                q = Review(m, s, 1)
                server = Supervisor(lag, permit)
                for t in range(-20, 21):
                    if t >= stop:
                        q.stop()
                        break
                    signal = np.zeros(95)
                    if t in (-20, 0) and q.trigger(t, signal):
                        server.submit(q.ticket, t)
                    q.receive(t, server.take(t))
                    if t in CLOCKS:
                        img = v["extra"][i] if q.captured and t >= 10 else None
                        j = q.decide(t, signal, img)
                        if j is not None:
                            self.assertEqual(plan["lens"][i], j, name)
                            break
                self.assertEqual(
                    plan["arrived"][i], NONE if q.arrived is None else q.arrived, name
                )
                self.assertEqual(bool(plan["permit"][i]), q.permit, name)
                self.assertEqual(
                    plan["wait"][i], stop if q.released is None else q.released, name
                )
                self.assertEqual(bool(plan["capture"][i]), q.captured, name)
                self.assertEqual(bool(plan["seen"][i]), q.seen, name)

    def test_attribution_preserves_prefix(self):
        src = np.arange(2000)
        for wait, clock in PHASES:
            for first in (0, 1):
                shifted = phased(src, 820, wait, clock, first)
                i, j = 820 + wait + first, 820 + clock + first
                np.testing.assert_array_equal(shifted[:i], src[:i])
                np.testing.assert_array_equal(shifted[i : i + 1159], src[j : j + 1159])
        with self.assertRaises(ValueError):
            phased(src, 820, 20, 0, 1)


class Plant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, record = earlier("practice")[2]
        cls.first = np.array(json.loads(record["x"])[69:74])

    def test_causal_observation(self):
        a = Held(self.c, self.first)
        s = a.f.sensor
        for i, t in reversed(list(enumerate((-20, *CLOCKS)))):
            past = a.r + t
            s.pad[past + 1 :] = np.nan
            s.encoder[past + 1 :] = 2147483647
            np.testing.assert_array_equal(
                evidence(s, self.first, a.reply, past), a.observations[i]
            )
        with self.assertRaises(ValueError):
            signals(s.pad, s.encoder, s.trim, self.first, a.reply)

    def test_fresh_rust_commands_match_branches(self):
        a = Held(self.c, self.first)
        prefix = a.f.s[: a.r * a.sub].copy()
        with patch.object(original, "visual", return_value=self.first[:4]):
            for name, wait in (("all_last", 20), ("all_expired", 5), ("denied", 5)):
                row, s, tr = run(self.c, model(), name, -1, keep=True)
                self.assertEqual(row["wait"], wait)
                self.assertEqual(row["permit"], int(name == "all_last"))
                self.assertEqual(row["writes"], a.r + wait + 1160)
                self.assertTrue(a.release(wait))
                a.handoff(parameters(frozen(ROOM), s.program, a.x))
                np.testing.assert_array_equal(s.output[: s.writes], a.options[s.finger])
                np.testing.assert_array_equal(a.late, s.late)
                np.testing.assert_array_equal(a.x, s.x)
                np.testing.assert_array_equal(
                    a.results(s.finger)[1], [row[k] for k in EFFECTS]
                )
                np.testing.assert_array_equal(prefix, a.f.s[: a.r * a.sub])
                self.assertIsNotNone(tr)

    def test_forced_wait_uses_frame_only_in_final_choice(self):
        def policy(width, finger):
            return {"width": width, "forest": [[[-1, *np.eye(7)[finger]]]]}

        weights = {"proprio": policy(275, 1), "visual": policy(283, 5)}
        a = Held(self.c, self.first)
        self.assertTrue(a.release(10))
        programs = []
        with (
            patch.object(original, "visual", return_value=self.first[:4]),
            patch("thumb_defer_live.visual", side_effect=[self.first[:4], [None] * 4]),
        ):
            for name, finger in (("practiced", 1), ("camera", 5), ("camera", 1)):
                row, s, _ = run(self.c, weights, name, 0, keep=True)
                self.assertEqual((row["wait"], s.finger), (10, finger))
                self.assertEqual(row["captured"], int(name == "camera"))
                self.assertEqual(row["used"], int(finger == 5))
                programs.append(s.program)
                a.handoff(parameters(frozen(ROOM), s.program, a.x))
                np.testing.assert_array_equal(s.output[: s.writes], a.options[finger])
        self.assertEqual(len(set(programs)), 1)


if __name__ == "__main__":
    unittest.main()
