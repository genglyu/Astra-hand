"""Regression tests for the gate, pre-exposure decision and matched evidence."""

import unittest
from unittest.mock import patch

import numpy as np
from thumb_attention import POLICY, Local, rules
from thumb_attention_data import commands
from thumb_attention_stats import audit, read, second, summarize
from thumb_attention_trials import run

FOLDER = POLICY.parents[1] / "reports/pen/thumb_attention"


class TestAttention(unittest.TestCase):
    def test_prefix_and_delay(self):
        for a in (0, 3):
            np.testing.assert_array_equal(commands(a)[:360], commands(1)[:360])
        p = Local("guard")
        for i in range(361):
            self.assertEqual(p.sample(i, [0, 0, 0, 0, 495300]), i == 350)
            self.assertEqual(p.update(i, None), 1 if i < 360 else 0)

    def test_no_image(self):
        with patch(
            "thumb_attention_trials.camera",
            side_effect=AssertionError("unexpected exposure"),
        ):
            d, _ = run(("light", 1304000, 2), "guard")
            self.assertEqual(d.frames, 0)
            self.assertEqual(d.seq, 1150)

    def test_baseline(self):
        for name in ["C", "guard", "band", "joint"]:
            d, r = run(("light", 1300000, 1), name)
            self.assertEqual(d.frames, int(name in ["C", "guard"]))
            self.assertEqual(r["passed"], 1)
            self.assertEqual(d.seq, 1150)

    def test_frozen(self):
        from thumb_attention_fit import band, train

        obj = train(FOLDER)
        obj["band"] = band(FOLDER, obj["guard"])
        self.assertEqual(obj, rules()[0])

    def test_reports(self):
        for file, rows in [
            ("summary", summarize(audit(FOLDER))),
            ("second", second(FOLDER)),
        ]:
            actual = [{k: str(v) for k, v in r.items()} for r in rows]
            self.assertEqual(actual, read(FOLDER / (file + ".csv")))


if __name__ == "__main__":
    unittest.main()
