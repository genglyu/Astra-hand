"""Counterexamples for the opportunity counts and independently driven wind tests."""

import tempfile
import unittest
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import thumb_relook_online as source
import thumb_trials
from thumb_pause_data import write_csv
from thumb_room_evidence import breakdown, classify, effect, stages
from thumb_room_exchange import branches, replace
from thumb_room_information import auc, barriers, resolution
from thumb_room_learning import FRAMEWORK, finding, record
from thumb_room_live import evidence, execute
from thumb_room_motion import ZERO
from thumb_room_policy import choices
from thumb_room_refine import history, resume
from thumb_room_sim import EFFECTS, Start, earlier
from thumb_room_stress import GUST, WINDOW, wind
from thumb_room_test import fixture


class Evidence(unittest.TestCase):
    def test_refinement_preserves_prefix_and_follows_direct_step_loop(self):
        item = next(a for a in earlier("practice") if a[0][3] == 2)
        s = Start(*item)
        self.assertTrue(s.handoff(ZERO)[0])
        f = s.f
        j = 1
        with self.assertRaises(ValueError):
            history(f, s.launch, 3)
        with self.assertRaises(ValueError):
            resume(s, j, 1, 31, 4)
        original, native = s.run(j, 1, keep=True)
        # A cut with the same solver settings cannot change a single value.
        check, same = resume(s, j, 1, 290, 2, keep=True)
        for k in EFFECTS:
            self.assertEqual(original[k], check[k])
        for k in ("q", "pivot", "v", "load", "ctrl"):
            np.testing.assert_array_equal(same[k], native[k])
        tick = s.launch + 33
        _, trace = resume(s, j, 1, 33, 4, keep=True)
        for k in ("q", "pivot"):
            np.testing.assert_array_equal(
                trace[k][: 4 * tick + 1 : 2], native[k][: 2 * tick + 1]
            )
        for k in ("v", "load"):
            np.testing.assert_array_equal(
                trace[k][: 4 * tick], np.repeat(native[k][: 2 * tick], 2, axis=0)
            )
        # Independent path. Do not reuse the split, the C++ update, the
        # expanded scoring buffer or the resume helper for the suffix.
        m, d, sensor = copy(f.m), copy(f.d), deepcopy(f.sensor)
        d.qvel[23] = s.v0 + 0.001
        for t in range(s.launch, len(s.options[j])):
            sub = 2 if t < tick else 4
            m.opt.timestep = 0.001 / sub
            m.opt.wind[:] = f.flow[1]
            sensor(t, m, d)
            d.ctrl[:] = s.options[j][t]
            for _ in range(sub):
                mj.mj_step(m, d)
        np.testing.assert_array_equal(d.qpos, trace["q"][-1])
        np.testing.assert_array_equal(d.qvel, trace["v"][-1])
        self.assertEqual(f.m.opt.timestep, 0.0005)
        self.assertEqual(f.tick, s.launch)

    def test_exchange_matches_world_velocity_and_restores_history(self):
        s = Start(*earlier("practice")[2])
        _, _, original = s.grid(ZERO)
        self.assertTrue(s.handoff(ZERO)[0])
        f = s.f
        q = f.d.qpos.copy()
        v = f.d.qvel.copy()
        recipient = np.r_[q[25:], v[22:]]
        donor = np.r_[0.5, 0.5, -0.5, 0.5, 0.02, -0.09, 0.1, 1.0, 2.0, -3.0]

        def world(quat, vel):
            data = copy(f.d)
            data.qpos[25:] = quat
            data.qvel[22:] = vel
            mj.mj_forward(f.m, data)
            w = np.empty(6)
            mj.mj_objectVelocity(
                f.m, data, mj.mjtObj.mjOBJ_BODY, f.m.body("pen").id, w, 0
            )
            return w

        lateral = v[22:].copy()
        lateral[1] = donor[5]
        np.testing.assert_array_equal(replace("lateral", recipient, donor), lateral)
        np.testing.assert_array_equal(
            replace("translation", recipient, donor), np.r_[donor[4:7], v[25:]]
        )
        rigid = replace("rigid", recipient, donor)
        np.testing.assert_allclose(
            world(q[25:], rigid), world(donor[:4], donor[4:]), atol=1e-12, rtol=0
        )
        with self.assertRaises(ValueError):
            replace("pose", recipient, donor)
        self.assertFalse(np.array_equal(branches(s, lateral), original))
        np.testing.assert_array_equal(branches(s, v[22:]), original)
        np.testing.assert_array_equal(f.d.qpos, q)
        np.testing.assert_array_equal(f.d.qvel, v)
        self.assertEqual(s.v0, v[23])

    def test_changing_solution_is_not_identical_reference(self):
        # One shared start, only the dynamic branch looks stable. Programs
        # 2 and 3 name the same motion. Program 4 is vetoed in the last group.
        d = {
            "sub": np.array([1, 2, 4, 4]),
            "seed": np.array([9, 9, 9, 10]),
            "params": np.array([[1], [2], [2], [3]]),
            "grid": np.zeros((4, 5, 7, 3, 1)),
            "hand": np.ones((4, 5, 2)),
        }
        d["grid"][:, 0] = 1
        d["grid"][:2, 1, 0] = 1
        d["grid"][2, 2:4, 0] = 1
        d["hand"][2, 4, 0] = 0
        results = list(resolution(d))
        self.assertEqual(results[0]["same_solution"], 1)
        all_steps = results[-1]
        self.assertEqual(all_steps["matched"], 1)
        self.assertEqual(all_steps["any_reached"], 2)
        self.assertEqual(all_steps["menu"], 21)
        self.assertEqual(all_steps["solvable_each"], 1)
        self.assertEqual(all_steps["same_solution"], 0)
        self.assertEqual(all_steps["commands_all_launched"], 14)
        self.assertEqual(all_steps["commands_changed_outcome"], 2)

    def test_review_checks_every_offset(self):
        base = [
            {
                "seed": "1",
                "sub": "2",
                "delta": str(d),
                "status": "launched",
                "restored": "1",
                "safe": "1",
                "ok": "1",
            }
            for d in (0, -1, 1)
        ]
        self.assertEqual(finding(base, base), "pass")
        for key in ("safe", "restored", "ok"):
            self.assertEqual(finding(base, base[:2] + [base[2] | {key: "0"}]), "fail")
        stopped = [
            r | {"safe": "", "restored": "", "ok": "0", "status": "support"}
            for r in base
        ]
        self.assertEqual(finding(base, stopped), "fail")
        self.assertEqual(finding(stopped, stopped), "unknown")
        with self.assertRaises(ValueError):
            finding(base, base[:2])

    @unittest.skipUnless(
        (FRAMEWORK / "target/release/weftlark-learn").exists(), "Rust Learning checker"
    )
    def test_isolated_learning_review(self):
        # Minimal, artificial records only. An actual evaluation checks all live
        # traces before calling the same offline review.
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            for name in (
                "pilot.npz",
                "search.npz",
                "rank_pose.npz",
                "rank_room.npz",
                "preparations.json",
                "policy.json",
                "paired.csv",
            ):
                (folder / name).write_bytes(b"test")
            for i, name in enumerate(("practice", "calibration")):
                np.savez(folder / (name + ".npz"), seed=[6240001 + i], sub=[1])
            trials = []
            for sub in (1, 2, 4):
                for name in ("old", "options", "compact", "aim"):
                    for d in (0, -1, 1):
                        trials.append(
                            {
                                "seed": "6300001",
                                "sub": sub,
                                "method": name,
                                "status": "launched",
                                "delta": d,
                                "safe": 1,
                                "restored": 1,
                                "ok": int(name != "options" or d != 1),
                            }
                        )
            write_csv(folder / "live.csv", [r for r in trials if r["method"] != "aim"])
            write_csv(
                folder / "live_nominee.csv", [r for r in trials if r["method"] == "aim"]
            )
            reviews = record(folder, folder, verified=True)["checks"]
            self.assertEqual(
                [r["rust"] for r in reviews], ["regression", "accepted", "accepted"] * 3
            )
            self.assertFalse(any(r["installed"] for r in reviews))

    def test_where_a_missing_option_first_appears(self):
        ok = np.zeros((6, 3, 3, 3), bool)
        ok[0, 0, 0] = True
        ok[1, 0, 1] = True
        ok[2, 1, 0] = True
        ok[3, 0] = np.eye(3)
        ok[4, :, 0] = np.eye(3)
        ok[5, :, :, :2] = True
        result = barriers(ok, np.zeros(6, int), np.zeros(6, int))
        np.testing.assert_array_equal(list(result.values()), np.eye(6))

    def test_tied_rank_probabilities(self):
        y = [0, 0, 1, 1]
        self.assertEqual(auc(y, y, 4)["auc"], 1.0)
        self.assertEqual(auc(y, y[::-1], 4)["auc"], 0.0)
        self.assertEqual(auc(y, [1] * 4, 4)["auc"], 0.5)
        self.assertEqual(auc(y, [0, 1, 1, 2], 4)["auc"], 0.875)
        self.assertEqual(auc([1] * 4, y, 4)["auc"], "")
        with self.assertRaises(ValueError):
            auc(y, [1, np.nan, 0, 2], 4)

    def test_partition(self):
        # A veto, invalid release, invalid earlier hold, absent success at -1,
        # no common strike, missed strike, and selected common strike.
        h = np.ones((7, 2))
        h[0, 0] = h[1, 1] = 0
        hist = np.arange(7) != 2
        g = np.zeros((7, 7, 3, 10))
        g[..., 1] = 1
        g[0, :, :, 1:] = np.nan
        g[3, 0, [0, 2], 0] = 1
        g[4, :3, :, 0] = 1 - np.eye(3)
        g[5, 1, :, 0] = 1
        g[6, :3, :, 0] = 1
        stats = classify(h, g, np.zeros(7, int), hist)
        self.assertEqual(stats["bad_start"].tolist(), [False, True, True] + [False] * 4)
        for k, i in (
            ("unknown", 0),
            ("invalid", 1),
            ("absent", 3),
            ("split", 4),
            ("miss", 5),
            ("three", 6),
        ):
            self.assertEqual(np.flatnonzero(stats[k]).tolist(), [i])
        self.assertEqual(stats["any_limit"].sum(), 0)
        self.assertEqual(stats["count"].sum(), 4)
        self.assertEqual(stats["common"].sum(), 2)
        data = {"grid": g[:, None], "effects": np.array(EFFECTS)}
        picks = stats | {"program": np.zeros(7, int), "finger": np.zeros(7, int)}
        tab = stages(data, picks, np.ones(7, bool))
        self.assertEqual((tab["n"], tab["launched"], tab["eligible"]), (7, 6, 4))
        self.assertEqual((tab["nominal_safe"], tab["three_safe"]), (6, 6))
        self.assertEqual((tab["nominal_ok"], tab["three_ok"]), (2, 1))
        self.assertEqual(stages(data, picks, np.arange(7) == 0)["median_degrees"], "")
        g[0, 1, :, 0] = 1
        with self.assertRaises(AssertionError):
            classify(h, g, np.zeros(7, int), hist)

    def test_pairing(self):
        a = {
            "three": np.array([1, 1, 0, 0], bool),
            "common": np.array([1, 1, 0, 1], bool),
        }
        b = {"three": ~a["three"], "common": np.array([0, 1, 1, 1], bool)}
        self.assertEqual(list(breakdown(a, b, np.ones(4, bool)).values()), [1] * 4)
        self.assertEqual(effect(a["three"], b["three"], 1)["p"], 1.0)
        self.assertEqual(effect([0, 1], [0, 1], 1)["p"], 1.0)
        self.assertEqual(effect([1] * 6, [0] * 6, 1)["p"], 2 / 64)
        for x, y in (([0], [1, 0]), ([2], [1]), ([0.1], [0.1]), ([], [])):
            with self.assertRaises(ValueError):
                effect(x, y, 1)

    def test_chosen_feedback_only(self):
        m = fixture()
        x = np.arange(90)[None, :]
        late = np.full((1, 6, 179), np.nan)
        late[0, 3] = 0
        data = {"x": x, "late": late}
        np.testing.assert_array_equal(choices(m, "options", data), [[3, 3]])
        a = evidence("options", x[0], late[0, 3])
        late[0, 3, -1] = 1
        b = evidence("options", x[0], late[0, 3])
        self.assertEqual(a["early_sha256"], b["early_sha256"])
        self.assertNotEqual(a["late_sha256"], b["late_sha256"])
        late[0, 3] = np.nan
        with self.assertRaises(ValueError):
            choices(m, "options", data)
        np.testing.assert_array_equal(choices(m, "compact", data), [[5, 1]])

    def test_gust_is_a_change_in_ambient_wind(self):
        # The Python plant reads wind once per physics step, independently
        # of the batched C++ integrator. Compare all ten physical outputs.
        c, r = next((c, r) for c, r in earlier("practice") if c[3] == 2)
        s = Start(c, r)
        s.handoff(s.old_params)
        sub, j = s.sub, s.old_finger
        self.assertTrue(s.transition[0])
        nominal = s.run(j, 0)
        np.testing.assert_array_equal(wind(s, j, 0), nominal)
        self.assertGreater(s.f.m.opt.density, 0)
        real_reset = thumb_trials.reset

        def make_reset(amount):
            class Flow:
                def __init__(self, flow):
                    self.flow = flow
                    self.i = 0

                def __getitem__(self, k):
                    a = self.flow[k].copy()
                    if s.launch <= self.i // sub < s.launch + WINDOW:
                        a[1] += amount
                    self.i += 1
                    return a

            def reset(*args):
                d, flow = real_reset(*args)
                return d, Flow(flow)

            return reset

        for change in GUST:
            s.run(j, 0.25)
            observed = wind(s, j, change)
            with (
                patch.object(source, "visual", return_value=s.x[-21:-17]),
                patch.object(thumb_trials, "reset", make_reset(change)),
            ):
                row, _ = execute(c, fixture(), "old", 0)
            np.testing.assert_array_equal(observed, [row[k] for k in EFFECTS])
            self.assertFalse(np.array_equal(observed, nominal))
            np.testing.assert_array_equal(s.run(j, 0), nominal)


if __name__ == "__main__":
    unittest.main()
