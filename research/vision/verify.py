"""Check sensor-only mode, report consistency and signed geometry without raw logs."""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from calibrated import PARAMETERS, WEIGHTS
from confidence import current
from monitor import PRIOR, Monitor, load
from partial import infer
from property_filter import (
    CLOCK,
    COEFFICIENTS,
    STAGE,
    PropertyMemory,
    combine,
    evidence,
    load_weights,
)
from short_view import MAX_SPAN_MS, short_view
from spin_camera import BAND_WIDTH_MM, FOCAL, PRINCIPAL, RADIUS, T

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/vision"


def read(name):
    return json.loads((REPORT / (name + ".json")).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestMonitor(unittest.TestCase):
    def test_blind(self):
        m = Monitor(load(dual=True))
        q = np.zeros(22)
        for t in range(0, 3360, 20):
            result = m.update(t, q, q)
            self.assertIsNone(result["age_ms"])
            self.assertIsNone(result["offset_sign"])
            self.assertFalse(result["forecasts"])
            if t == 20:
                with self.assertRaises(ValueError):
                    m.update(t + 20, q, q)
            m.after_action(t, [14.0, 0.0, 0.70, 38.0])
        self.assertEqual(m.finish(), {"rgb": False, "fusion": False})

    def test_age_follows_arrival(self):
        y = {
            "age": np.array([20, 40, 60, 80, 20, 40, 60]),
            "flags": np.ones((7, 4)),
            "valid": np.array([1, 0, 0, 0, 1, 0, 0]),
            "width": np.ones((7, 3, 2)),
        }
        np.testing.assert_array_equal(current(y), [False] * 4 + [True] * 3)
        y["flags"][5, 0] = 0.3
        np.testing.assert_array_equal(current(y), [False] * 4 + [True, False, False])
        m = Monitor(load())
        blank = np.full((360, 480, 3), 95, dtype=np.uint8)
        q = np.zeros(22)
        with self.assertRaises(ValueError):
            m.update(0, q, None, rgb=blank, exposure=0)
        frame = m.update(0, q, None, rgb=blank, exposure=-20, partial=True)
        for k in ("observed", "inferred", "offset_sign", "age_ms"):
            self.assertIsNone(frame[k])

    def test_one_sided_projection(self):
        # Construct exact camera-space moments, with two ordered adjacent
        # rings. Test the admission geometry independently of sensor labels.
        from partial import BASIS, CAMERA

        axis = np.array([-0.8, 0.6, 0.0])
        center = np.array([0.0, 0.0, 0.55])
        point = 1000.0 * (CAMERA.pos + center @ BASIS)
        prior = np.r_[point, axis @ BASIS]
        z = center[2] - np.pi * RADIUS / 4
        diameter = 2 * RADIUS * FOCAL / z
        width = BAND_WIDTH_MM * 0.001 * FOCAL / z
        slope = 0.06 * FOCAL / z * axis[:2]
        v = np.zeros((6, 8))
        for idx in [0, 1]:
            v[idx, :2] = PRINCIPAL + slope * T[idx]
            v[idx, 2] = diameter * width
            v[idx, 3:6] = [diameter**2 / 12, diameter**2 / 12, 0]
            v[idx, 6:] = [12, 50]
        self.assertIsNotNone(infer(v, prior, [4, 7], 40))
        for bad in (
            v[::-1],
            v[[1, 0, 2, 3, 4, 5]],
            v[[3, 4, 5, 0, 1, 2]],
            np.zeros_like(v),
        ):
            self.assertIsNone(infer(bad, prior, [4, 7], 40))
        self.assertIsNone(infer(v, prior, [4, 7], 280))
        self.assertIsNone(infer(v, prior, [16, 7], 40))

    def test_hashes(self):
        self.assertEqual(read("training")["observer_sha256"], digest(WEIGHTS))
        for file in ("desk", "closed"):
            data = read(file)
            self.assertEqual(data["observer_sha256"], digest(WEIGHTS))
            self.assertEqual(data["frozen_sha256"], digest(PRIOR))
            self.assertEqual(data["rgb_calibration_sha256"], digest(PARAMETERS))
        for s in ("pose", "stops", "partial", "properties", "deadlines"):
            ElementTree.parse(REPORT / (s + ".svg"))

    def test_case_trace(self):
        html = (REPORT / "trace.html").read_text()
        data = json.loads(html.split("const data=", 1)[1].split(";\n", 1)[0])
        self.assertEqual(len(data), 3)
        with (REPORT / "partial_placements.csv").open() as f:
            log = list(csv.DictReader(f))
        for mode, row in zip(("strict", "half", "triplet"), data, strict=True):
            start = next(x for x in log if x["mode"] == mode)
            self.assertEqual(
                (start["group"], start["pair"], start["sign"]), ("opposite", "0", "-1")
            )
            self.assertEqual(int(row["passed"]), int(start["pass1"]))
            self.assertEqual(len(row["age"]), 165)
            self.assertEqual(sum(row["blocked"][::2]), 30)
            last = -10000
            for i, v in enumerate(row["input"]):
                self.assertEqual(v == -1, bool(i % 2))
                if v == 2:
                    self.assertNotEqual(mode, "strict")
                    self.assertTrue(row["blocked"][i])
                if v == 1:
                    self.assertFalse(row["blocked"][i])
                    last = i * 20 - 20
                self.assertEqual(row["age"][i], i * 20 - last)
            for lead in (20, 40, 80):
                forecast = row[str(lead)]
                show = np.asarray(forecast["show"], bool)
                self.assertEqual(show.shape, (165,))
                for column in ("mm", "deg"):
                    values = np.array(forecast[column])
                    self.assertEqual(values.shape, show.shape)
                    self.assertTrue(np.isfinite(values).all())
                self.assertTrue((np.array(row["age"])[show] + lead <= 260).all())

    def test_property_memory(self):
        # No controller revision is visible before 720 ms. A stale image
        # disallows output but never reallocates the original actor estimate.
        y = {
            "valid": np.broadcast_to(CLOCK % 40 == 0, (3, 168)).copy(),
            "age": np.broadcast_to(20 + CLOCK % 40, (3, 168)),
            "width": np.full((3, 168, 3, 2), 5.0),
            "flags": np.ones((3, 168, 4)),
            "properties": np.broadcast_to([11.0, 16.0, 0.8], (3, 168, 3)).copy(),
        }
        y["valid"][0, 64:114] = False
        y["properties"][1, :, 0] = -16.0
        d = np.broadcast_to([16.0, 10.0, 0.6, 39.0], (3, 2, 4)).copy()
        d[0, 0] = [12.0, 14.0, 0.75, 40.0]
        sources, ok = evidence(y, d)
        estimate, signs = combine(sources, load_weights()[STAGE])
        later = d.copy()
        later[0, 1] = [20.0, -9.0, 0.9, 30.0]
        changed, _ = evidence(y, later)
        np.testing.assert_array_equal(changed[0, 0, :36], sources[0, 0, :36])
        self.assertFalse(np.array_equal(changed[0, 0, 36], sources[0, 0, 36]))
        _, altered = combine(changed, load_weights()[STAGE])
        self.assertEqual(altered[0, 0, 36], 0)
        history = PropertyMemory()
        for r in range(3):
            reader = SimpleNamespace(sensor=SimpleNamespace(values=[], repeat=r > 0))
            for i, t in enumerate(CLOCK):
                reader.sensor.values.append({k: a[r, i] for k, a in y.items()})
                a = d[r, int(t >= 720)]
                packet = history.update(reader, t, a)
                self.assertEqual(packet is not None, ok[0, r, i])
                if packet is not None:
                    self.assertEqual(
                        packet["offset_mm"] is not None, signs[0, r, i] != 0
                    )
                    self.assertGreaterEqual(signs[0, r, i], 0)
                    for j, v in enumerate(packet.values()):
                        if v is not None:
                            self.assertAlmostEqual(v, estimate[0, r, i, j])
                if t == 0:
                    with self.assertRaises(ValueError):
                        history.update(reader, t, a)
        self.assertFalse(ok[0, 0, 100])
        self.assertFalse(signs[0, 1, -1])
        with self.assertRaises(ValueError):
            history.update(reader, 0, d[0, 0])

    def test_continuous_records(self):
        for trial in ("continuous", "shifted"):
            data = read(trial)
            with (REPORT / (trial + "_offsets.csv")).open() as f:
                wrong = list(csv.DictReader(f))
            with (REPORT / (trial + "_axes.csv")).open() as f:
                axes = list(csv.DictReader(f))
            if trial == "shifted":
                self.assertEqual(digest(COEFFICIENTS), data["property_weights_sha256"])
                one = data["shifted"]
                with (REPORT / "shifted_signs.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 288)
                self.assertEqual(
                    sum(int(row["agreement_wrong"]) for row in rows),
                    one["continuous_sign"]["agreement"]["ever_wrong"],
                )
                self.assertEqual(
                    sum(int(row["ever_wrong"]) for row in rows),
                    one["continuous_sign"]["direct"]["ever_wrong"],
                )
                self.assertEqual(
                    sum(t["within_3"] for t in one["phase_ms"].values()),
                    one["within_full"][-1],
                )
                self.assertEqual(len(one["phase_ms"]), 12)
                for i in range(0, 288, 2):
                    a, b = rows[i : i + 2]
                    self.assertEqual(
                        (a["group"], a["pair"], a["phase_ms"]),
                        (b["group"], b["pair"], b["phase_ms"]),
                    )
                    self.assertEqual((a["sign"], b["sign"]), ("-1", "1"))
                one["axes"] = one["all_ticks"]
                data = {"shifted": one}
            for name, entry in data.items():
                for lead, item in entry["axes"].items():
                    matched = [
                        r for r in axes if r["mode"] == name and r["lead_ms"] == lead
                    ]
                    self.assertEqual(len(matched), item["reversals"])
                    self.assertLessEqual(item["reported"], item["possible"])
                rules = (
                    ("direct", "after_entry", "weighted_only", "agreement")
                    if trial == "shifted"
                    else ("direct",)
                )
                for rule in rules:
                    s = (
                        entry["sign"]
                        if trial == "continuous"
                        else entry["continuous_sign"][rule]
                    )
                    self.assertEqual(s["silent"] + s["reported"], entry["placements"])
                    matched = [
                        r for r in wrong if r["mode"] == name and r["rule"] == rule
                    ]
                    self.assertEqual(len(matched), s["ever_wrong"])
                    self.assertEqual(
                        sum(int(r["wrong_ticks"]) for r in matched), s["wrong_ticks"]
                    )

    def test_streaming_report(self):
        result = read("property_replay")
        summary = read("shifted")["shifted"]
        rule = summary["continuous_sign"]["agreement"]
        self.assertEqual(result["placements"], summary["placements"])
        self.assertEqual(result["ticks"], summary["rounds"] * 168)
        self.assertEqual(result["eligible_changed"], 0)
        self.assertEqual(result["sign_changed"], 0)
        self.assertEqual(result["placements_reporting"], rule["reported"])
        self.assertEqual(result["placements_ever_wrong"], rule["ever_wrong"])
        self.assertEqual(result["signed_ticks"], rule["reported_ticks"])
        self.assertLess(max(result["max_difference_on_common_outputs"]), 0.0003)

    def test_quarter_turn(self):
        self.assertEqual(MAX_SPAN_MS, 120)
        frames = dict.fromkeys([20, 40, 80])
        for age, accepted in (
            (None, []),
            (-20, []),
            (0, []),
            (20, [20, 40, 80]),
            (40, [20, 40, 80]),
            (60, [20, 40]),
            (80, [20, 40]),
            (100, [20]),
            (120, []),
            (260, []),
        ):
            packet = {"forecasts": frames, "age_ms": age}
            short = short_view(packet)
            self.assertEqual(list(short), accepted)
            self.assertEqual(list(frames), [20, 40, 80])
        records = read("deadline_diagnostics")
        self.assertEqual(records["shifted"]["standard"]["20"]["reversals"], 4)
        self.assertEqual(records["shifted"]["quarter_turn"]["20"]["reversals"], 0)
        self.assertEqual(records["example"]["id"], 254)

    def test_deadline_records(self):
        result = read("long_gap")["long_gap"]
        stats = result["deadlines"]
        with (REPORT / "long_gap_coverage.csv").open() as f:
            cases = list(csv.DictReader(f))
        with (REPORT / "long_gap_axes.csv").open() as f:
            errors = list(csv.DictReader(f))
        self.assertEqual(len(cases), 240)
        for phase in range(0, 480, 40):
            self.assertEqual(sum(int(r["phase_ms"]) == phase for r in cases), 20)
        self.assertTrue(
            all(int(r["short_reports"]) <= int(r["total_reports"]) for r in cases)
        )
        for name, col, flag in (
            ("standard", "total_reports", "ever_wrong"),
            ("quarter_turn", "short_reports", "short_ever_wrong"),
        ):
            rule = stats[name]
            total = sum(int(r[col]) for r in cases)
            reported = sum(rule[h]["reported"] for h in ("20", "40", "80"))
            self.assertEqual(total, reported)
            self.assertEqual(sum(int(r[flag]) for r in cases), rule["ever_wrong"])
            bad = [r for r in errors if name == "standard" or int(r["short_allowed"])]
            self.assertEqual(len({r["id"] for r in bad}), rule["ever_wrong"])
            for h in ("20", "40", "80"):
                self.assertEqual(
                    sum(r["lead_ms"] == h for r in bad), rule[h]["reversals"]
                )
                self.assertEqual(
                    rule[h]["possible"], rule[h]["reported"] + rule[h]["silent"]
                )
        for r in errors:
            self.assertEqual(
                int(r["age_ms"]) + int(r["lead_ms"]) <= MAX_SPAN_MS,
                bool(int(r["short_allowed"])),
            )

    def test_outcomes(self):
        for name in (
            "desk",
            "closed",
            "guard",
            "pilot",
            "partial",
            "shifted",
            "long_gap",
        ):
            if not (REPORT / (name + ".json")).exists():
                self.fail(f"Missing result: {name}")
            data = read(name)
            for item in data.values():
                if not isinstance(item, dict) or "stop" not in item:
                    continue
                n = 640 if name == "desk" else item["placements"]
                for r in item["stop"].values():
                    self.assertEqual(r["no_call"] + r["called"], n)
                    self.assertEqual(r["correct_local"] + r["false_local"], r["called"])
                    self.assertEqual(
                        r["correct_full"] + r["failed_prefix_only"], r["correct_local"]
                    )
                    self.assertEqual(r["correct_full"] + r["false_full"], r["called"])
                    self.assertLessEqual(2 * r["both_full"], r["correct_full"])
                if name in ("pilot", "partial", "guard", "shifted", "long_gap"):
                    for v in item["pose"].values():
                        for k in ("near", "away"):
                            self.assertLessEqual(
                                v["current_" + k]["windows"], v["basic_" + k]["windows"]
                            )
            if name in ("pilot", "partial", "shifted", "long_gap"):
                with (REPORT / (name + "_placements.csv")).open() as f:
                    rows = list(csv.DictReader(f))
                for mode in {r["mode"] for r in rows}:
                    subset = [r for r in rows if r["mode"] == mode]
                    self.assertEqual(len(subset), data[mode]["placements"])
                    self.assertEqual(
                        len({(r["group"], r["pair"]) for r in subset}) * 2, len(subset)
                    )
                    passed = np.array(
                        [[int(r[f"pass{i}"]) for i in (1, 2, 3)] for r in subset]
                    )
                    cumulative = (
                        np.logical_or.accumulate(passed, axis=1).sum(0).tolist()
                    )
                    self.assertEqual(cumulative, data[mode]["within_full"])
                    for key, r in data[mode]["stop"].items():
                        round_number = np.array([int(s[key]) for s in subset])
                        approved = round_number > 0
                        self.assertEqual(int(approved.sum()), r["called"])
                        actual = passed[approved, round_number[approved] - 1]
                        self.assertEqual(int(actual.sum()), r["correct_full"])
            if name == "desk":
                self.assertEqual(data["gap200"], data["one_endpoint"])
                self.assertEqual(data["blind_brake"]["stop"]["rgb"]["called"], 0)
                self.assertEqual(data["blind"]["stop"]["horizons"]["called"], 0)


if __name__ == "__main__":
    unittest.main()
