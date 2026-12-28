"""Sensor causality, corner geometry, stop and paired evidence regressions."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from desk_evidence import check_turn, confirmed_budgets, decision_paths, probability
from desk_landing import returns, verified_holds
from desk_pair import placement
from desk_relief import compare_onset, onset
from desk_relief_export import ramp
from desk_resume import existing
from desk_sweep import GRIP, SIZES, sweep_cases
from desk_wrist import displacement, geometry, rotation_mrad, windows
from hand import ROOT
from hand_stack import Veto
from pass_delay import CHANNELS, NOMINAL_MS, CalibratedStream, opening_delay
from pass_load import LoadController, agree, features, linear
from pass_path import CENTER, NORMAL, Route, Routes
from pass_policy import PROBE, Stream
from pass_variation import BASIS, BOUNDS, VariedRoutes, perturbations
from pen_condition import Controller
from pen_response import pre
from pick_check import cases
from pick_corner import PAIRS, TASK_GRIP, TASK_PAIRS, TASK_SEED, corner_cases
from pick_slide import instructions, support_margin
from pick_world import NQ
from spin import FWD
from table_vision import DECK, Sight
from turn_batch import replay, signals
from turn_sense import REVISE, STEPS


class StopDecisionPaths(unittest.TestCase):
    def test_extra_pickups_spend_opportunities_without_changing_denominators(self):
        rows = []
        for i, (spins, attempts, accepted) in enumerate(
            ((1, 1, True), (3, 2, True), (0, 0, False), (1, 3, True))
        ):
            rows.append(
                {
                    "case": {"group": "all", "sign": 1 if i % 2 else -1},
                    "confirmed_success": accepted,
                    "tries": attempts,
                    "spin": [{}] * spins,
                    "regrips": 0,
                    "nudges": 0,
                }
            )
        result = confirmed_budgets(rows)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["spin_attempts"]["scenes"], [2, 2, 3])
        self.assertEqual(result["spin_attempts"]["both"], [0, 0, 1])
        self.assertEqual(result["spin_plus_extra_pickups"]["scenes"], [1, 1, 2])
        self.assertEqual(result["spin_plus_extra_pickups"]["both"], [0, 0, 0])

    def test_only_matching_prefixes_can_explain_success_changes(self):
        planned, sensor = [], []
        for i, passed in enumerate((True, False, True)):
            audit = {"prefix_ms": 3440, "motor_sha256": "a", "position_sha256": "b"}
            b = {
                "id": i,
                "case": {"id": i},
                "spin": [{"success": passed}],
                "elapsed_ms": 3440,
                "success": passed,
                "sensor_stop": True,
                "safe": True,
                "landing_audit": audit,
            }
            a = b | {
                "spin": b["spin"] + [{"success": not passed}],
                "elapsed_ms": 6800,
                "success": not passed,
                "sensor_stop": False,
                "safe": not passed,
                "violations_ms": {"shaft": 5000} if passed else {},
            }
            if i == 2:
                a["landing_audit"] = audit | {"motor_sha256": "other"}
            sensor.append(b)
            planned.append(a)
        paths = decision_paths(planned, sensor)
        self.assertEqual(paths["shortened"], [0, 1])
        self.assertEqual(paths["avoided_later_violation"], [0])
        self.assertEqual(paths["missed_later_pass"], [1])
        self.assertEqual(paths["stopped_without_local_pass"], [1])


class WristGeometry(unittest.TestCase):
    def test_known_translation_and_rigid_rotation(self):
        self.assertAlmostEqual(
            displacement(np.array([[1, 0, 0], [1.003, 0.004, 0]])), 5
        )
        a = 0.002
        s, c = np.sin(a), np.cos(a)
        R = np.array([np.eye(3), [[c, -s, 0], [s, c, 0], [0, 0, 1]]])
        self.assertAlmostEqual(rotation_mrad(R), 2.0)

    def test_five_turns_and_brake(self):
        angle = 2 * np.pi * np.clip((np.arange(3361) - 240) / 480, 0, 5)
        n = np.outer(np.cos(angle), FWD)
        n[:, 1] -= np.sin(angle)
        center = np.zeros_like(n)
        passed, turns = geometry(n, center)
        self.assertTrue(passed)
        self.assertAlmostEqual(turns[-1], 5.0)
        center[-1, 0] = 2.0
        self.assertFalse(geometry(n, center)[0])

    def test_no_reference_reset_during_a_retry(self):
        first = {"t": 500, "state": "spin", "probe_ms": 80, "side": 0}
        retry = dict(first, t=3940, probe_ms=0)
        another = dict(first, t=10000, side=1)
        row = {"events": [first, retry, another], "spin": [{}, {}, {}]}
        self.assertEqual([len(g) for g in windows(row)], [2, 1])
        retry["t"] += 1
        with self.assertRaises(AssertionError):
            windows(row)


class OpeningPlacement(unittest.TestCase):
    def test_complete_opening_ramp_is_unique_after_the_hold(self):
        request = np.zeros((800, 22))
        request[200:560, 0] = np.arange(1, 361)
        request[560:, 0] = 360
        self.assertEqual(ramp(request), 200)
        for malformed in (request[:559], request[180:], request[:160]):
            with self.assertRaises(ValueError):
                ramp(malformed)


class ProbeFallback(unittest.TestCase):
    def test_fusion_rejects_disagreement(self):
        a = np.array([1.0, -4.0, 4.0, 0.0, 17.0])
        b = np.array([3.0, -12.0, -1.0, -8.0, 15.0])
        np.testing.assert_array_equal(agree(a, b), [2.0, -8.0, 0.0, 0.0, 15.5])
        e = np.zeros((1, 11, 22))
        e[:, :, :13] = 1.0
        e[:, :, 17] = 2.0
        np.testing.assert_array_equal(features(e), np.zeros((1, 16)))
        with self.assertRaises(ValueError):
            features(e[:, 1:])

    def test_fallback_only_affects_offset_and_missing_images(self):
        root = ROOT / "models"
        actor = dict(np.load(root / "desk_spin.npz"))
        net = actor | dict(np.load(root / "training/probe_load.npz"))
        bank = np.load(root / "training/desk_starts_v2.npz")
        seen = set()
        for p, e in zip(bank["frames"], bank["enc"], strict=True):
            old = Controller(actor).probe(p, e, extracted=True)
            updated = LoadController(net).probe(p, e.tolist(), extracted=True)
            n = np.isfinite(p).all((1, 2)).sum()
            if n < 2:
                raw = pre(net, p[None], e[None])[:, 1]
                old[1] = agree(raw, linear(net, e[None]))[0]
                seen.add("used" if old[1] else "abstained")
            else:
                seen.add("visible")
            np.testing.assert_array_equal(old, updated)
        self.assertEqual(seen, {"visible", "used", "abstained"})


class Sensors(unittest.TestCase):
    def test_response_channel_selection_and_range(self):
        u = np.zeros((360, 22))
        u[:, CHANNELS] = np.arange(360)[:, None] * 0.003
        for excess, expected in ((0, 0), (1.8, 0), (5.6, 6), (13, 10), (19, 0)):
            q = u.copy()
            q[:, CHANNELS] -= 0.003 * (NOMINAL_MS + excess)
            q[:, :12] = 99
            lag, advance = opening_delay(u, q)
            self.assertAlmostEqual(lag, NOMINAL_MS + excess)
            self.assertEqual(advance, expected)

    def test_missing_or_silent_opening(self):
        u = np.zeros((360, 22))
        self.assertEqual(opening_delay(u, u), (None, 0))
        for bad in (u[:-1], u[:, :-1], u + np.nan):
            with self.assertRaises(Veto):
                opening_delay(u, bad)

    def test_segment_preview_does_not_change_base_commands(self):
        # Isolate optional correction from the hand model. No new packet or
        # segment may be consumed on an odd tick or across the last command.
        block = np.broadcast_to(np.arange(40)[:, None] * 0.001, (40, 22)).copy()
        before = block.copy()
        controller = object.__new__(CalibratedStream)
        controller.advance, controller.reduce = 6, True
        controller.peak = controller.relief = controller.reduced_ms = 0
        controller.cmd, controller.at = block, 0
        controller.agent = SimpleNamespace(net={"min_u": -1, "max_u": 1})
        controller.horizon = True
        angles = np.zeros(22)
        angles[19] = 0.4
        previous = None
        with patch.object(
            Stream, "update", lambda self, ms, q: block[(ms - PROBE) // 2]
        ):
            for t in range(len(block) * 2):
                action = controller.update(t + PROBE, angles)
                if t % 2:
                    np.testing.assert_array_equal(action, previous)
                if t % 20 == 16:
                    np.testing.assert_array_equal(action, controller.prior)
                if t in (0, 78):
                    self.assertAlmostEqual(action[0], block[t // 2, 0])
                if t == 40:
                    self.assertGreater(action[0], block[t // 2, 0])
                self.assertLessEqual(controller.relief, 0.040)
                previous = action.copy()
        self.assertGreater(controller.reduced_ms, 0)
        np.testing.assert_array_equal(before, block)

    def test_future_observations_do_not_rewrite_predictions(self):
        model = dict(np.load(ROOT / "models/turn_sense.npz"))
        bank = {
            "q": np.ones((1, STEPS, 9)),
            "u": np.ones((1, STEPS, 9)),
            "px": np.full((1, STEPS // 2, 4), np.nan),
            "repeat": np.zeros(1),
            "d": np.zeros((1, 2, 4)),
        }
        cut = REVISE
        first = replay(model, signals(model, bank))
        bank["q"][:, cut:] *= 0.5
        bank["u"][:, cut:] *= 0.2
        bank["px"][:, cut // 2 :] = 74.0
        bank["d"][:, 1, :] += 1
        second = replay(model, signals(model, bank))
        np.testing.assert_array_equal(first[:, :cut], second[:, :cut])
        self.assertFalse(np.array_equal(first[:, cut:], second[:, cut:]))


class ExchangeGeometry(unittest.TestCase):
    def test_random_targets_are_paired_and_are_hidden_from_release(self):
        data = cases(39102853, {"opposite": 24, "mixed": 24})
        changes = perturbations(39102854, data)
        self.assertEqual(changes, perturbations(39102854, data))
        self.assertEqual(len(changes), len(data) // 2)
        for delta in changes:
            route = VariedRoutes(None, delta)
            np.testing.assert_allclose(
                (route.center - CENTER) @ BASIS * 1000, delta[:3]
            )
            self.assertAlmostEqual(np.linalg.norm(route.normal), 1.0)
            self.assertTrue(np.all(abs(np.asarray(delta)) <= BOUNDS))
            raw = Route(np.zeros(1), np.zeros(1), 0, 0, route.center, route.normal)
            with patch.object(Routes, "get", return_value=raw):
                gate = route.get(None, None, None)
            np.testing.assert_array_equal(gate.center, CENTER)
            np.testing.assert_array_equal(gate.normal, NORMAL)
        with self.assertRaises(ValueError):
            perturbations(39102854, data[::-1])
        with self.assertRaises(ValueError):
            VariedRoutes(None, BOUNDS * 1.01)


class Recovery(unittest.TestCase):
    def test_preserve_completed_failures_and_ignore_only_torn_tail(self):
        opt = SimpleNamespace(samples=False, record=0)
        cfg = {"cases": cases(39102853, {"opposite": 1})}
        row = {
            "id": 0,
            "case": cfg["cases"][0],
            "success": False,
            "safe": False,
            "declared": False,
            "held": False,
        }
        part = Mock()
        raw = json.dumps(row).encode() + b"\n"
        part.read_bytes.return_value = raw + b'{"id":'
        with patch("builtins.print"):
            self.assertEqual(existing([part], cfg, opt), {0: row})
        part.read_bytes.return_value = raw + raw
        with self.assertRaises(AssertionError):
            existing([part], cfg, opt)
        part.read_bytes.return_value = json.dumps(row | {"id": 1}).encode()
        with self.assertRaises(AssertionError):
            existing([part], cfg, opt)
        part.read_bytes.return_value = raw + b'{"id":\n'
        with self.assertRaises(json.JSONDecodeError):
            existing([part], cfg, opt)


class InterventionOnset(unittest.TestCase):
    def test_action_boundary_and_no_spin(self):
        q = np.arange(121, dtype=float)[:, None]
        u = q[1:].copy()
        r = {
            "id": 1,
            "elapsed_ms": 120,
            "events": [{"t": 15, "state": "spin", "probe_ms": 80}],
            "case": {"sign": 1},
        }
        stamp = onset(r, q, u)
        self.assertEqual(stamp["ms"], 95)
        u[95] = 0
        self.assertEqual(stamp, onset(r, q, u))
        u[94] = 0
        other = onset(r, q, u)
        self.assertNotEqual(stamp, other)
        a, b = (r | {"onset_audit": s} for s in (stamp, other))
        self.assertEqual(compare_onset([a], [b])["mismatched_ids"], [1])
        self.assertEqual(onset(r | {"events": []}, q, u)["ms"], 120)


class DeskSweep(unittest.TestCase):
    def test_prespecified_areas_and_transfer_pairing(self):
        data = sweep_cases()
        self.assertEqual(data, sweep_cases())
        self.assertEqual(len(perturbations(GRIP, data)), sum(SIZES.values()))
        self.assertEqual(
            {k: sum(r["group"] == k for r in data[::2]) for k in SIZES}, SIZES
        )
        for r in data[::2]:
            x, y = r["xy"]
            reach = 0.065 * np.abs([np.cos(r["yaw"]), np.sin(r["yaw"])]) + 0.006
            gap = min(np.array([min(x - 0.157, 0.817 - x), 0.585 - abs(y)]) - reach)
            self.assertGreaterEqual(gap, 0.0015)
            if r["group"] == "rim":
                self.assertLessEqual(gap, 0.0185)
            self.assertEqual(r["drop"], r["group"] == "drop")
            self.assertEqual(r["perturb"] == "hardware", r["group"] == "hardware")

    def test_confirm_free_return_once_and_exclude_placed_pen(self):
        h = np.full(84, 90.0)
        pad = np.zeros(84, dtype=bool)
        pad[3:15] = True
        touch = np.zeros_like(pad)
        touch[[25, 32, 57]] = True
        self.assertEqual(returns(h, pad, touch, []), [26])
        self.assertEqual(returns(h, pad, touch, [(12, 26)]), [])
        pad[15] = True
        self.assertEqual(returns(h, pad, touch, []), [])
        pad[33:42] = True
        h[52:] = -2
        self.assertEqual(returns(h, pad, touch, []), [53])
        self.assertEqual(returns(h, np.zeros_like(pad), touch, []), [])

    def test_recovered_requires_a_declared_physical_hold(self):
        row = {"events": [{"state": "held", "t": 300, "hand": "left"}]}
        q = np.zeros((301, NQ + 7))
        q[:, NQ + 2] = DECK + 0.09
        q[:, NQ + 3] = q[:, NQ + 5] = 2**-0.5
        hits = np.zeros((300, 2), int)
        hits[:, 1] = 3
        self.assertEqual(verified_holds(row, q, hits), [300])
        hits[:30, 1] = 0
        self.assertEqual(verified_holds(row, q, hits), [])
        hits[:, 1] = 3
        q[-1, NQ] += 0.005
        self.assertEqual(verified_holds(row, q, hits), [])


class CustomPlacement(unittest.TestCase):
    def test_pair_keeps_partial_overhang_and_all_seeded_quantities(self):
        # No path or visibility test may filter a hard starting location.
        a, b = placement(21, 817, -580, 170)
        np.testing.assert_allclose(a["xy"], [0.817, -0.58], rtol=0, atol=1e-15)
        self.assertEqual(a["yaw"], np.deg2rad(170))
        self.assertEqual(a["z"], cases(21, {"mixed": 1})[0]["z"])
        self.assertEqual(a | {"sign": 1, "z": [a["z"][0], -a["z"][1], a["z"][2]]}, b)
        explicit = placement(21, 500, 0, -45, 13, 4, 0.73)
        self.assertEqual([r["z"] for r in explicit], [[13, -4, 0.73], [13, 4, 0.73]])

    def test_invalid_ballast_or_nonfinite_pose_rejected(self):
        for field, value in (
            ("seed", -1),
            ("x_mm", 950),
            ("y_mm", 800),
            ("yaw_deg", np.nan),
            ("mass_g", 0),
            ("com_mm", 17),
            ("com_mm", 0),
            ("mu", -1),
        ):
            row = {"seed": 21, "x_mm": 500, "y_mm": 0, "yaw_deg": 45}
            row[field] = value
            with self.assertRaises(ValueError):
                placement(**row)


class Corners(unittest.TestCase):
    def test_stress_distribution_preserves_pairs_and_footprint(self):
        data = corner_cases()
        self.assertEqual(data, corner_cases())
        self.assertEqual(len(data), 2 * PAIRS)
        for a, b in zip(data[::2], data[1::2], strict=True):
            self.assertEqual(
                a | {"sign": 1, "z": [a["z"][0], -a["z"][1], a["z"][2]]}, b
            )
            reach = 0.065 * np.abs([np.cos(a["yaw"]), np.sin(a["yaw"])]) + 0.006
            gaps = np.array([0.817, 0.585]) - np.abs(a["xy"]) - reach
            self.assertTrue((gaps >= 0.0015).all())
            self.assertTrue((gaps <= [0.0265, 0.0135]).all())

    def test_new_corners_and_identical_perturbations_by_pair(self):
        full = corner_cases(TASK_SEED, TASK_PAIRS)
        self.assertEqual(len(full), 2 * TASK_PAIRS)
        self.assertEqual(full, corner_cases(TASK_SEED, TASK_PAIRS))

        def xy(rows):
            return {tuple(r["xy"]) for r in rows}

        self.assertEqual(len(xy(full)), TASK_PAIRS)
        self.assertFalse(xy(full) & xy(corner_cases()))
        offsets = perturbations(TASK_GRIP, full)
        self.assertEqual(offsets, perturbations(TASK_GRIP, full))
        self.assertEqual(len(offsets), len(full) // 2)
        with self.assertRaises(ValueError):
            perturbations(TASK_GRIP, full[2:3] + full[1:])
        self.assertEqual(len({tuple(v) for v in offsets}), TASK_PAIRS)

    def test_mirrored_guard_only_at_risk(self):
        for sign in (-1, 1):
            sight = Sight(0, 0.714, sign * 0.552, sign * 1.09, (), 0)
            base = list(instructions(sight))
            guard = list(instructions(sight, edge_guard=True))
            self.assertEqual([x[0] for x in base], ["pinch_draw", "roll_in"])
            self.assertEqual(
                [x[0] for x in guard], ["pinch_draw", "tip_draw", "roll_in"]
            )
            place = np.array([0.714, -0.552, 0.006])
            shaft = np.array([np.cos(1.09), -np.sin(1.09), 0])
            self.assertGreater(support_margin(place + guard[1][4], shaft), 0)
            self.assertLess(support_margin(place + guard[2][4], shaft), 0)
            middle = Sight(0, 0.454, sign * 0.152, sign * 1.09, (), 0)
            self.assertNotIn(
                "tip_draw", [x[0] for x in instructions(middle, edge_guard=True)]
            )


class Criteria(unittest.TestCase):
    def test_every_cycle_including_brake_is_required(self):
        turn = {
            "reasons": [],
            "wrist_mrad": 0.1,
            "other_hand_ms": 0,
            "net": 5.01,
            "stop_drift_deg": 1,
            "stop_span_mm": 0.1,
            "min_radius": 0.4,
            "cycles": [[1, i, 0.4, 0.5, 1] for i in range(1, 6)],
            "valid": 5,
            "five": True,
            "success": True,
        }
        check_turn(turn)
        for key, value in (
            ("stop_drift_deg", 7),
            ("wrist_mrad", 10),
            ("other_hand_ms", 1),
            ("stop_span_mm", 2),
            ("net", 5.07),
        ):
            with self.assertRaises(AssertionError):
                check_turn(turn | {key: value})
        turn["cycles"][2][-1] = 0.90
        with self.assertRaises(AssertionError):
            check_turn(turn)

    def test_opposite_ballasts_remain_a_cluster(self):
        # Every pair has one pass. Independent row resampling would give a
        # spurious positive-width interval here.
        result = probability(
            [{"case": {"group": "g"}, "success": bool(i % 2)} for i in range(8)]
        )
        self.assertEqual(result["ci95"], [0.5, 0.5])
        self.assertEqual(result["both"], 0)


if __name__ == "__main__":
    unittest.main()
