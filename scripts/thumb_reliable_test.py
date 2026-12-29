"""Tests of causal inference, archived simulation evidence and model integration."""

import unittest
from unittest.mock import patch

import numpy as np
from thumb_attention_stats import read
from thumb_reliable import MODEL, Reliable, decide, model, predict, windows
from thumb_reliable_data import prefix
from thumb_reliable_drift import Adaptive, adaptive, early_means, score
from thumb_reliable_fit import errors
from thumb_reliable_live import check
from thumb_reliable_stats import summary

REPORT = MODEL.parents[1] / "reports/pen/thumb_reliable"


class ReliabilityTest(unittest.TestCase):
    def test_stream(self):
        case = ("draft", 1801000, 1)
        q, _ = prefix(case)
        for mode in ("clean", "bias", "both", "jump", "walk", "fastwalk"):
            enc = (
                np.rint((q * 1e6 + errors(mode, case[1])) / 100).astype(np.int32) * 100
            )
            prob = predict(windows(enc), model())[0]
            z = score(early_means(q[None], [case[1]], mode))[0]
            for skill, expected in [
                (Reliable(), decide(prob, model())),
                (Adaptive(), adaptive(prob, z)),
            ]:
                for t, row in enumerate(enc, 1):
                    self.assertEqual(skill.sample(t, row), t == 350 and expected == "C")
                self.assertEqual(skill.request, expected)
                np.testing.assert_allclose(skill.prob, prob, atol=1e-6)
                for t in range(351, 360):
                    self.assertEqual(skill.update(t, None), 1)
                self.assertEqual(
                    skill.update(360, None), 0 if expected == "C" else expected
                )

    def test_limits(self):
        self.assertEqual(decide([0.01, 0.2, 0.1], model()), 1)
        self.assertEqual(decide([0.01, 0.2, 0.9], model()), "C")
        self.assertEqual(adaptive([0.01, 0.2, 0.1], 1), "C")
        self.assertEqual(adaptive([0.01, 0.2, 0.9], -5), 1)

    def test_pairing(self):
        for split, folder in [("test", REPORT), ("confirm", REPORT / "confirm")]:
            rows = [{k: str(v) for k, v in r.items()} for r in summary(folder, split)]
            self.assertEqual(rows, read(folder / "summary.csv"))

    def test_replay(self):
        for name, folder in [("reliable", REPORT), ("adaptive", REPORT / "confirm")]:
            rows = read(folder / "live.csv")
            for mode in ["both", "fastwalk"] if name == "adaptive" else ["both"]:
                for frames in ("0", "1"):
                    r = next(
                        x
                        for x in rows
                        if x.get("mode", "both") == mode and x["frames"] == frames
                    )
                    job = ((r["group"], int(r["seed"]), int(r["substeps"])), mode, name)
                    if frames == "0":
                        with patch(
                            "thumb_attention_trials.camera",
                            side_effect=AssertionError("unexpected RGB"),
                        ):
                            actual = check(job)
                    else:
                        actual = check(job)
                    for k, v in actual.items():
                        if k in ("p1", "p3", "fault", "z"):
                            self.assertAlmostEqual(v, float(r[k]), delta=3e-6)
                        else:
                            self.assertEqual("" if v is None else str(v), r[k])


if __name__ == "__main__":
    unittest.main()
