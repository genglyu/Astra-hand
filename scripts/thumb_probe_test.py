"""Probe regression, causal inference, tactile escalation, and paired archive checks."""

import unittest

import numpy as np
from thumb_attention_stats import read
from thumb_probe import (
    MODEL,
    PULSES,
    SLOTS,
    Estimate,
    alarm,
    command,
    evidence,
    model,
    review,
)
from thumb_probe_data import split
from thumb_probe_delay import shifted
from thumb_probe_live import run
from thumb_probe_stats import arms, report
from thumb_probe_trials import nominal
from thumb_timing import look
from thumb_timing_data import targets

ARCHIVE = MODEL.parents[1] / "reports/pen/thumb_probe"


class TestProbe(unittest.TestCase):
    def test_windows(self):
        for i in range(len(PULSES)):
            for dt in range(3):
                u = shifted(i, dt)
                for t in SLOTS:
                    self.assertTrue(np.all(u[t : t + 11] == u[t - 1]))
                np.testing.assert_array_equal(u[:110], command(0)[:110])
                np.testing.assert_array_equal(u[370:], targets(112)[370:])
                np.testing.assert_array_equal(
                    u[110 + dt : 370], command(i)[110 : 370 - dt]
                )

    def test_sensor_only(self):
        q = np.ones((1, 371, 13))
        pad = np.full((1, 371), 0.137)
        for t in SLOTS:
            z = pad.copy()
            z[:, t + 1 :] = 20
            changed = q.copy()
            changed[:, t + 1 :] = 1000000
            np.testing.assert_array_equal(evidence(q, pad, t), evidence(changed, z, t))
            self.assertFalse(alarm(t, z[0]))
            z[:, t - 19 : t + 1] = 0
            self.assertTrue(alarm(t, z[0]))
        self.assertFalse(
            any(look(model(), i, evidence(q, pad, t)[0]) for i, t in enumerate(SLOTS))
        )

    def test_trim(self):
        for probed, key in [(False, "rest"), (True, "ref")]:
            np.testing.assert_array_equal(nominal(probed), model()[key])
            est = Estimate(model()[key])
            for t in range(110):
                est.read(t, model()[key][t] + 133, 0.137)
            est.read(110, np.zeros(22), 0.137)
            np.testing.assert_allclose(est.trim, 133, atol=1e-9)

    def test_review(self):
        z = np.full(371, 0.137)
        good = [310, 244, 180, 100]
        self.assertEqual(review(90, z, good), "launch.checked")
        for obs in [None, [310, 270, 179, 100]]:
            self.assertEqual(review(90, z, obs), "hold.replan")
        self.assertEqual(review(90, z * 0, good), "hold.replan")
        self.assertEqual(review(90, z * 0, good, True), "support.recheck")
        self.assertEqual(review(280, z, None), "catch.fallback")
        self.assertEqual(review(280, z, good), "catch.visual")

    def test_archive(self):
        from thumb_probe_stats import verify_support

        verify_support(ARCHIVE)
        self.assertEqual(
            [{k: str(v) for k, v in row.items()} for row in report(ARCHIVE)],
            read(ARCHIVE / "summary.csv"),
        )

    def test_online(self):
        for tag in ("normal", "heavy", "late", "miss", "drop", "start"):
            rows = arms(ARCHIVE, tag)["shifted"]
            groups = split("test", 32) if tag == "normal" else split("stress", 3)
            seen = set()
            for case, row in zip(groups, rows, strict=True):
                if row["advice"] in seen:
                    continue
                seen.add(row["advice"])
                got = run(case, "shifted", tag)
                self.assertEqual(
                    {k: str(v) if v is not None else "" for k, v in got.items()}, row
                )


if __name__ == "__main__":
    unittest.main()
