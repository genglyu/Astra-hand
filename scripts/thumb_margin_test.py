"""Verify paired tolerance, shadow forecasts, receipt integrity and negative control."""

import hashlib
import json
import unittest

import numpy as np
from thumb_margin import decide, estimate
from thumb_margin_fit import labels, train
from thumb_margin_plot import page
from thumb_margin_stats import REPORT, read, summary, waiting


class Margin(unittest.TestCase):
    def test_order_and_sign(self):
        np.testing.assert_array_equal(
            labels(np.array([[1, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 1, 1, 1, 1]])),
            [[1, 0, 1, 0, 0], [1, 0, 0, 1, 0], [0, 0, 0, 0, 0]],
        )

    def test_fit(self):
        fit = train(REPORT)
        with np.load(REPORT / "policy.npz", allow_pickle=False) as f:
            self.assertEqual(set(f.files), set(fit))
            for k in fit:
                np.testing.assert_array_equal(fit[k], f[k])
            self.assertEqual(decide(f, "s2_local", np.zeros(51), 4), "unknown")
            self.assertEqual(decide(f, "s1_rgb", np.zeros(51), 1), "unknown")
            self.assertEqual(decide(f, "s1_local", np.full(51, np.nan), 1), "unknown")
            with self.assertRaises(ValueError):
                estimate(f, "s1_local", np.zeros(55))

    def test_shadow(self):
        stats, rows = summary(REPORT)
        self.assertEqual(len(rows), 960)
        result = [
            (r["candidates"], r["correct"], r["wrong_dense"])
            for r in stats
            if r["variant"] == "local" and r["group"] == "all"
        ]
        self.assertEqual(result, [(35, 31, 5), (74, 60, 14), (0, 0, 0)])
        self.assertEqual(
            [x["passed"] for x in waiting(REPORT) if x["delay_ms"] == 10], [42, 63]
        )

    def test_scan(self):
        self.assertEqual(page(REPORT), (REPORT / "scan.html").read_text())
        source = [
            r
            for f in ["test_1", "test_2", "test_4", "interior"]
            for r in read(REPORT / f"{f}.csv")
        ]
        by_key = {(x["seed"], x["sub"], x["urad"]): x for x in source}
        scan = read(REPORT / "scan.csv")
        self.assertEqual(len(scan), 726)
        for row in scan:
            key = (row["seed"], row["sub"], row["urad"])
            if key in by_key:
                self.assertEqual(by_key[key], row)
        self.assertEqual(by_key["5820154", "1", "-100"]["stable"], "0")

    def test_delivery(self):
        obj = json.loads((REPORT / "receipt.json").read_text())
        self.assertEqual(
            obj["proposal"]["payload"],
            hashlib.sha256((REPORT / "policy.npz").read_bytes()).hexdigest(),
        )
        self.assertEqual(obj["missing"], "artifact_mismatch")
        self.assertEqual(
            obj["recovery_check"]["result"]["decisions"],
            [{"state": "protect", "reason": "no_recovery"}],
        )


if __name__ == "__main__":
    unittest.main()
