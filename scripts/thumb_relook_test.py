"""Timing, causality, contact, numeric parity, veto and frozen-learning checks."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import thumb_relook_catch as catch
import thumb_relook_catch_fit as intercept
import thumb_relook_cue as cue
import thumb_relook_deadline as deadline
import thumb_relook_evidence as evidence
import thumb_relook_exam as exam
import thumb_relook_fast as fast
import thumb_relook_fit as fit
import thumb_relook_fresh as fresh
import thumb_relook_handover as transfer
import thumb_relook_motor as motor
import thumb_relook_online as online
import thumb_relook_reflex as reflex
import thumb_relook_signal as signals
import thumb_relook_tolerance as tolerance
import thumb_relook_value as value
from thumb_pause import PHOTO, RETURN, plan
from thumb_pause_data import SHIFTS, Local, N, grade, trial
from thumb_relook_actions import BANK, apply
from thumb_relook_audit import check_online, physical, rows
from thumb_relook_data import EARLY, LATE, LATENCY, REPORT, cases, jobs
from thumb_relook_eval import cache, row
from thumb_relook_grasp import H, T, check, eligible, regrip, supported
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import integers, limits


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = online.learned(REPORT)
        cls.d = fit.archive(REPORT, "test")

    def test_preserve_prefix(self):
        lo, hi, initial, step = limits()
        for delay in (30, 180, 550):
            reply = PHOTO + delay
            grasp = regrip(delay, UNIVERSAL)
            for shift in SHIFTS:
                z = plan(True, delay, shift)
                np.testing.assert_array_equal(grasp[: reply + T], z[: reply + T])
                self.assertEqual(len(grasp), len(z) + H)
                self.assertLessEqual(len(grasp), N)
                for act in BANK:
                    cmd = apply(z, act, reply)
                    stop = reply + (EARLY + LATENCY if act[0] == "thumb" else RETURN)
                    np.testing.assert_array_equal(cmd[:stop], z[:stop])
                    q = integers(cmd).astype(np.int64)
                    np.testing.assert_array_equal(q[0], initial)
                    self.assertTrue(((q >= lo) & (q <= hi)).all())
                    self.assertTrue((np.abs(np.diff(q, axis=0)) <= step).all())
        self.assertFalse(eligible([0, 243.7, -0.4, 0]))
        with self.assertRaises(ValueError):
            integers([np.nan])

    def test_dynamic_length_and_fork(self):
        fast.build()
        for sub in (1, 2, 4):
            c = next(c for c in cases("test", sub) if c[0] == 6230058)
            seed, group, mode, _, delay, _ = c
            reply = PHOTO + delay
            z = apply(regrip(delay, UNIVERSAL), BANK[5], reply + H)
            opt = fast.Fork(c, z, reply + T)
            r, a, s = opt.evaluate(z, True, 0, True)
            check(r, a, s, opt.sensor, reply, sub)
            sensor = Local(seed, mode, sub, True)
            sensor.sense_until = 1000
            u = np.full((N, 22), np.nan)
            u[: len(z)] = z
            loads = np.zeros((N * sub, 2))
            base, t = trial(
                ("refined", group, seed, sub, -1),
                True,
                targets=u,
                servo=sensor,
                sides=loads,
                prefix_ms=N - 1150,
                finished=lambda i, cmd=z: i == len(cmd),
            )
            b = grade(c, True, 0, base, t, sensor, loads)
            check(b, t, loads, sensor, reply, sub)
            self.assertEqual(b, r)
            for key in ("q", "v", "ctrl", "pivot", "rotation"):
                np.testing.assert_array_equal(t[key], a[key])
            np.testing.assert_array_equal(loads[: len(s)], s)
            np.testing.assert_array_equal(sensor.pad, opt.sensor.pad)
            with self.assertRaises(ValueError):
                opt.evaluate(z + 0.0001, True, 0)
        with self.assertRaises(ValueError):
            trial(("refined", "still", 0, 1, -1), True, finished=lambda i: True)

    def test_stability_requires_actual_pen_contact(self):
        pad = np.full((2000, 3), 0.05)
        local = type("Sensor", (), {"pad": pad})()
        trace = {"q": np.zeros((2001, 29))}
        sides = np.ones((2000, 2))
        reply = 300
        for load, span, reading, expected in [
            (0.01, 0.0009, 0.03, 1),
            (0.005, 0, 0.03, 0),
            (0.01, 0.001, 0.03, 0),
            (0.01, 0, 0.02, 0),
        ]:
            sides[reply + H - 25, 0] = load
            trace["q"][reply + H, 22] = span
            pad[reply + H - 24, 1] = reading
            self.assertEqual(supported(pad, reply), reading > 0.02)
            result = {"ok": 1}
            check(result, trace, sides, local, reply, 1)
            self.assertEqual(result["ok"], expected)

    def test_velocity_counterexample_in_python(self):
        # Independent implementation of the intervention in the original step loop.
        for sub in (1, 2, 4):
            c = next(c for c in cases("confirm", sub) if c[0] == 6240053)
            start = [
                r
                for r in rows(REPORT, "handover.csv")
                if r["seed"] == "6240053" and int(r["sub"]) == sub
            ]
            seed, group, mode, _, delay, _ = c
            launch = int(start[0]["launch"])
            z = transfer.controls(c, int(start[0]["action"]))
            base = None
            for expected in start:
                sensor = Local(seed, mode, sub, True)
                sensor.sense_until = 1000
                sides = np.zeros((len(z) * sub, 2))

                def intervene(
                    t, m, d, s=sensor, onset=launch, change=expected["delta_mm_s"]
                ):
                    s(t, m, d)
                    if t == onset:
                        d.qvel[23] += float(change) / 1000

                score, trace = trial(
                    ("refined", group, seed, sub, -1),
                    True,
                    targets=z,
                    sides=sides,
                    prefix_ms=launch - 110,
                    servo=intervene,
                )
                r = grade(c, True, 0, score, trace, sensor, sides)
                check(r, trace, sides, sensor, PHOTO + delay, sub)
                for key in (
                    "turn",
                    "solo",
                    "stable",
                    "safe",
                    "degrees",
                    "dist_mm",
                    "ready",
                    "restored",
                    "ok",
                ):
                    self.assertEqual(r[key], float(expected[key]))
                history = trace["q"][: launch * sub + 1]
                if base is None:
                    base = history
                np.testing.assert_array_equal(history, base)
        self.assertEqual([r["ok"] for r in start], ["1", "0", "0", "0", "0"])

    def test_cue_has_no_first_image_or_advice(self):
        model = cue.load(REPORT)
        self.assertEqual((model["low"], model["high"]), (0.1, 0.8))
        person = cue.Cue(model, "cue_ask")
        with patch.object(
            cue, "infer", side_effect=[[p] for p in (0.1, 0.11, 0.8, 0.81)]
        ):
            self.assertEqual(
                [person.assess(None)[2] for _ in range(4)], [False, True, True, False]
            )
        c = cue.samples()[0]
        z = np.empty((N, 22))
        z[:20] = online.reference()[:20]
        sensor = online.Controller(c, None, z)
        sensor.cue = cue.Cue(model, "cue_blind")
        with (
            patch.object(
                online, "visual", side_effect=AssertionError("unauthorized exposure")
            ),
            patch.object(
                online, "advise", side_effect=AssertionError("unexpected advice")
            ),
        ):
            trial(
                ("refined", c[1], c[0], c[3], -1),
                True,
                targets=z,
                prefix_ms=N - 1150,
                servo=sensor,
                finished=lambda i: i > 20 and i == sensor.launch + 1040,
            )
        self.assertIsNone(sensor.first)
        self.assertIsNone(sensor.image)
        self.assertIn(sensor.action, range(1, 8))

    def test_only_chosen_exposure(self):
        d, m = self.d, self.model
        original = cache(m, d)
        hidden = d | {
            k: np.full_like(d[k], np.nan) for k in ("view", "after_view", "urgent")
        }
        fallback = cache(m, hidden)
        for k in (1, 2):
            np.testing.assert_array_equal(original[k][1], fallback[k][1])
        for i in range(len(d["cases"])):
            r = row(m, hidden, fallback, i, "full")
            a = row(m, d, original, i, "delayed")
            self.assertEqual(r["used"], 0)
            for key in ("risk", "regrip", "action", "launch", "status", "ok"):
                self.assertEqual(r[key], a[key])
        with self.assertRaises(ValueError):
            fit.decide(m["normal"], d["x"][0], d["first"][0], 0, LATE)
        with self.assertRaises(ValueError):
            fit.decide(m["normal"], d["x"][0], d["first"][0], 0, 0, d["first"][0])

    def test_camera_late_or_dropped(self):
        d = self.d
        i = 58
        case = d["cases"][i]
        expected = rows(REPORT, "test_decisions.csv")[i]
        self.assertEqual(case[0], 6230058)
        ix = int(np.flatnonzero(d["ix"] == i)[0])
        image = d["after_view"][ix, 1].tolist()
        sample = d["first"][i].tolist()
        for lag, seen, goal in [(10, image, 1), (11, image, 0), (10, [None] * 4, 0)]:
            with patch.object(online, "visual", side_effect=[sample, seen]) as capture:
                r, _, s = online.replay(
                    (REPORT, case, expected), True, lag=lag, verify=False
                )
            self.assertEqual(capture.call_count, 2)
            self.assertEqual(
                (r["stamp"], r["used"], r["ok"], r["launch"]), (100, goal, 1, 558)
            )
            # This case succeeds even if the planned late image is missing.
            self.assertEqual(s.action, 5)
        with patch.object(online, "visual", return_value=[None] * 4):
            old = online.replay((REPORT, case, expected), previous=True)
            self.assertEqual((old["status"], old["ok"]), ("image", 0))

    def test_practice_only(self):
        seen = set()
        for split in (
            "old",
            "pilot",
            "train",
            "cal",
            "test",
            "confirm",
            "cue",
            "fresh",
            "tolerance",
        ):
            seeds = {c[0] for c in jobs(split)}
            self.assertFalse(seen & seeds)
            seen.update(seeds)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for k in ("train", "cal"):
                for a in REPORT.glob(k + "_*.npz"):
                    (root / a.name).symlink_to(a)
            self.assertEqual(fit.fit(root), self.model)
            exam.fit(root)
            self.assertEqual(
                json.loads((root / "exam.json").read_text()),
                json.loads((REPORT / "exam.json").read_text()),
            )
            ask = exam.review(root, self.model)
            self.assertTrue(ask(None, None, 0.48))
            self.assertFalse(ask(None, None, 0.39))
            self.assertFalse(ask(None, None, 0.53))
            cue.fit(root)
            motor.fit(root)
            for file in ("cue.json", "motor.json"):
                self.assertEqual(
                    (root / file).read_bytes(), (REPORT / file).read_bytes()
                )

    def check_table(self, name, results):
        self.assertEqual(
            rows(REPORT, name + ".csv"),
            [{k: str(v) for k, v in r.items()} for r in results],
        )

    def test_confirmed_pairs_and_timing(self):
        self.check_table(
            "confirmation",
            (a for k in ("confirm", "confirm_fine") for a in exam.summarize(REPORT, k)),
        )
        self.check_table(
            "deadline",
            (
                r
                for split in ("test", "fine", "confirm", "confirm_fine")
                for r in deadline.summaries(REPORT, split)
            ),
        )
        for name, data in zip(evidence.TABLES, evidence.audit(REPORT), strict=True):
            self.check_table(name, data)

    def test_delivery_fields_and_remaining_actions(self):
        self.check_table("handover_summary", transfer.analyze(REPORT))
        self.check_table("options_summary", transfer.feasible(REPORT))
        with patch.object(transfer, "rows", wraps=rows) as read:
            table = rows(REPORT, "options.csv")
            table[0]["minus"] = "1" * 6
            read.side_effect = [rows(REPORT, "handover.csv"), table]
            with self.assertRaises((AssertionError, IndexError)):
                list(transfer.feasible(REPORT))

    def test_retime_is_causal(self):
        command = regrip(400, UNIVERSAL)
        launch = len(command) - 1040
        before = integers(command)
        for shift in catch.SHIFTS:
            after = integers(catch.retime(command, launch, shift))
            np.testing.assert_array_equal(
                before[: launch + catch.ACT + 1], after[: launch + catch.ACT + 1]
            )
            np.testing.assert_array_equal(before[-500:], after[-500:])
            for axis in range(22):
                a, b = (np.diff(v[:, axis]) for v in (before, after))
                np.testing.assert_array_equal(a[a != 0], b[b != 0])
        with self.assertRaises(ValueError):
            catch.retime(command, launch, 100)
        encoder = np.zeros((N, 22))
        touch = np.ones((N, 3))
        encoder[launch + catch.SEE + 1 :] = np.nan
        touch[launch + catch.SEE + 1 :] = np.nan
        self.assertTrue(np.isfinite(catch.local(touch, encoder, launch)).all())
        touch[launch - reflex.LEAD + 1 :] = np.nan
        encoder[launch - reflex.LEAD + 1 :] = np.nan
        self.assertTrue(
            np.isfinite(reflex.feedback(encoder, touch, launch - reflex.LEAD)).all()
        )

    def test_reuse_only_available_information(self):
        blank = np.full(4, np.nan)
        for idx in (0, -1):
            x = self.d["after"][idx]
            deaf = cue.Cue(cue.load(REPORT), "cue_blind").flick(x, True)
            self.assertEqual(
                motor.selector(REPORT, "first_pad")(x, True, blank, blank), deaf
            )
            self.assertEqual(
                motor.selector(REPORT, "gate_motor")(x, True, blank, None), deaf
            )
            with self.assertRaises(ValueError):
                motor.selector(REPORT, "first_motor")(x, True, blank, None)
        self.check_table("cue", cue.summarize(REPORT))
        self.check_table("motor", motor.summarize(REPORT))

    def test_intercept_keeps_prior_if_late_or_missing(self):
        # Pick a real development case where using the image changes a command.
        d = intercept.archive(REPORT, "train")
        methods = fresh.actions(d, intercept.policy(REPORT))
        prior = methods["touch"][0]
        act, ask, used = methods["intercept"]
        i = int(np.flatnonzero(used & (act != prior))[0])
        j = int(np.flatnonzero(~ask)[0])
        z = regrip(400, UNIVERSAL)
        s = SimpleNamespace(
            launch=len(z) - 1040, pad=None, encoder=None, install=Mock(), commands=z
        )
        view = d["rgb"].reshape(-1, 4)[i].tolist()
        for k, lag, image, available in (
            (i, 10, view, True),
            (i, 11, view, False),
            (i, 10, [None] * 4, False),
            (j, 10, view, False),
        ):
            controller = intercept.Intercept(REPORT, 42, lag)
            with (
                patch.object(intercept, "visual", return_value=image) as capture,
                patch.object(intercept, "local", return_value=d["x"][k // 3, k % 3]),
            ):
                s.install.reset_mock()
                for delta in range(catch.SEE - 1, catch.ACT + 1):
                    controller.tick(
                        s, s.launch + delta, SimpleNamespace(qpos=np.zeros(29))
                    )
                    if delta < catch.ACT:
                        s.install.assert_not_called()
                        self.assertFalse(controller.used)
                self.assertEqual(capture.call_count, int(ask[k]))
            self.assertEqual(controller.used, available)
            expected = int(act[k] if available else prior[k])
            self.assertEqual(controller.index, expected)
            s.install.assert_called_once()
            target, when = s.install.call_args.args
            self.assertEqual(when, s.launch + catch.ACT)
            np.testing.assert_array_equal(
                target, catch.retime(z, s.launch, catch.SHIFTS[expected])
            )

    def test_intercept_and_reflex_share_all_three_starts(self):
        for split in ("train", "cal", "confirm", "fresh"):
            with np.load(REPORT / f"{split}_catch.npz") as f:
                data = dict(f)
            pairs = catch.stimuli(REPORT, split)
            catch.verify(REPORT, split, pairs, data)
            if split == "confirm":
                with np.load(REPORT / "confirm_reflex.npz") as f:
                    self.check_table(
                        "reflex_summary",
                        reflex.report(REPORT, f["x"], rows(REPORT, "options.csv")),
                    )
            if split == "fresh":
                with np.load(REPORT / "fresh_reflex.npz") as f:
                    for key in ("seed", "sub"):
                        np.testing.assert_array_equal(data[key], f[key])
                    y, ix = f["y"], f["selected"]
                    np.testing.assert_array_equal(
                        y[np.arange(len(ix)), :, ix], data["y"][:, :, 0, 0]
                    )
                    scan = [
                        {
                            "sub": sub,
                            "selected": a,
                            "nominal": m,
                            "minus": low,
                            "plus": h,
                        }
                        for sub, a, (m, low, h) in zip(f["sub"], ix, y, strict=True)
                    ]
                    self.check_table(
                        "fresh_reflex", reflex.report(REPORT, f["x"], scan)
                    )

    def test_practice_the_handover_without_fresh_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pattern in (
                "train_*.npz",
                "cal_*.npz",
                "confirm_catch*.npz",
                "policy.json",
                "cue.json",
                "cue_rust.csv",
                "motor_rust.csv",
                "value_inputs.npz",
            ):
                for item in REPORT.glob(pattern):
                    (root / item.name).symlink_to(item)
            for module, name in (
                (intercept, "catch"),
                (value, "value"),
                (reflex, "reflex"),
            ):
                module.fit(root)
                fn = name + ".json"
                self.assertEqual((root / fn).read_bytes(), (REPORT / fn).read_bytes())
        self.assertFalse({c[0] for c in fresh.cases()} & {c[0] for c in cue.samples()})
        self.check_table("value", value.summarize(REPORT))
        self.check_table("fresh", fresh.summarize(REPORT))

    def test_tolerance_uses_no_evaluation_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key in (
                "train_reflex.npz",
                "cal_reflex.npz",
                "confirm_reflex.npz",
                "options.csv",
            ):
                (root / key).symlink_to(REPORT / key)
            with np.load(REPORT / "fresh_reflex.npz") as z:
                np.savez(
                    root / "fresh_reflex.npz", **{k: z[k] for k in z.files if k != "y"}
                )
            tolerance.fit(root)
            self.assertEqual(
                (root / "tolerance.json").read_bytes(),
                (REPORT / "tolerance.json").read_bytes(),
            )
        y = np.array([True, True, False, False])
        for score, area in [
            ([0, 0, 0, 0], 0.5),
            ([1, 1, 0, 0], 1),
            ([0, 0, 1, 1], 0),
            ([1, 0, 0, 0], 0.75),
        ]:
            self.assertEqual(tolerance.discrimination(y, np.array(score), 1)[0], area)
        self.assertEqual(tolerance.discrimination(y[:2], np.ones(2), 1), ("", "", ""))
        with self.assertRaises(ValueError):
            tolerance.inputs(np.zeros(179), -1)
        with self.assertRaises(ValueError):
            tolerance.predict(
                tolerance.frozen(REPORT)["models"],
                tolerance.inputs(np.full(179, np.nan), 3),
            )

    def test_hidden_signal_preserves_veto_and_never_guesses_the_start(self):
        self.check_table("signal", signals.summarize(REPORT))
        # The 0.25 ms grasp lost support before its scheduled edge at 541 ms.
        c = next(k for k in signals.trials() if k[0] == 6250017 and k[3] == 4)
        r = signals.exercise((REPORT, c))
        self.assertEqual((r["prefix"], r["edge_ms"], r["absent"]), (489, None, "grip"))
        with self.assertRaises(ValueError):
            signals.execute((REPORT, c, "cue_blind"), signal=lambda t: True)
        c = signals.trials()[0]
        job = (REPORT, (*c[:4], None, c[-1]), "cue_blind")
        with self.assertRaises(ValueError):
            signals.execute(job)
        late = signals.execute(job, signal=lambda t: t == PHOTO + 551)
        self.assertEqual(
            (late["status"], late["outcome"], late["launch"]),
            ("missing_cue", "unknown", ""),
        )

    def test_tolerance_causality_and_grid(self):
        data = self.d
        i = 58
        case = data["cases"][i]
        with patch.object(
            online, "visual", return_value=data["first"][i].tolist()
        ) as observe:
            r = tolerance.observe((REPORT, case))
        observe.assert_called_once()
        self.assertTrue(r["regrip"])
        x, samples = tolerance.check_branch((case, r))
        np.testing.assert_array_equal(
            tolerance.predict(tolerance.frozen(REPORT)["models"], x),
            [r[k] for k in tolerance.METHODS],
        )
        self.assertEqual(tuple(u["delta_mm_s"] for u in samples), tolerance.GRID)
        self.check_table("tolerance", tolerance.summarize(REPORT))
        self.check_table("tolerance_mixing", tolerance.check_mixing(REPORT))

    def test_records(self):
        check_online(REPORT, "old")
        actual = physical(REPORT, "test") + physical(REPORT, "fine")
        self.assertEqual(
            rows(REPORT, "rust_summary.csv"),
            [{k: str(v) for k, v in r.items()} for r in actual],
        )
        for r in actual:
            self.assertEqual(r["float_gain"] + r["float_loss"], 0)
        failed = next(
            a
            for a in rows(REPORT, "test_rust.csv")
            if a["policy"] == "full" and a["seed"] == "6230130" and a["sub"] == "1"
        )
        self.assertEqual(failed["status"], "launched")
        self.assertGreater(float(failed["dist_mm"]), 2)
        self.assertEqual(failed["outcome"], "failure")


if __name__ == "__main__":
    unittest.main()
