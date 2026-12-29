"""Check branch isolation, one-branch replay, calibration and physical parity."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import relook_budget as budget
import relook_compare as compare
import relook_policy as policy
import relook_rotation as rotation

ROOT = Path(__file__).resolve().parents[1] / "reports/relook"


def saved(kind):
    return json.loads((ROOT / f"{kind}_policy.json").read_text())


class TransferTest(unittest.TestCase):
    def test_fixed_gate_and_occlusion(self):
        self.assertTrue(policy.ask({"threshold": -2}, None))
        self.assertFalse(policy.ask({"threshold": 2}, None))
        m = saved("apple")
        v = policy.read(ROOT, "apple", "test")
        r = next(r for r in v if not r["first"])
        d = policy.select(m, r, "always")
        self.assertEqual((d["look"], d["used"]), (0, 0))
        u = next(r for r in v if r["first"] and r["image"] is None)
        d = policy.select(m, u, "always")
        self.assertEqual((d["look"], d["used"]), (1, 0))
        self.assertEqual(d["action"], policy.select(m, u, "local")["action"])
        self.assertIsNone(rotation.optical(np.zeros((2, 3)), np.ones((2, 3))))

    def test_no_unrequested_information(self):
        m = saved("ball")
        for r in policy.read(ROOT, "ball", "test"):
            action = policy.select(m, r, "policy")
            self.assertEqual(action["other_frame"] + action["look"], 0)
            # Replacing every unchosen branch and marker must not affect the live choice.
            j = str(action["action"])
            masked = r | {
                "image": [np.nan] * 4,
                "first": False,
                "branches": {j: r["branches"][j]},
            }
            self.assertEqual(action, policy.select(m, masked, "policy"))
        with self.assertRaises(ValueError):
            policy.infer(m["local"], np.full(m["local"]["width"], np.nan))

    def test_live_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for file in ROOT.glob("*.jsonl"):
                (path / file.name).symlink_to(file)
            for k in policy.TASKS:
                self.assertEqual(saved(k), policy.fit(path, k))
            compare.report(path)
            models = budget.train(path)
            self.assertTrue(
                all(m["local"] == models["success"]["local"] for m in models.values())
            )
            budget.report(path, models)
            for name in (
                "summary.csv",
                "paired.csv",
                "decisions.csv",
                "preferences.csv",
                "preferences.json",
            ):
                self.assertEqual(
                    (ROOT / name).read_bytes(), (path / name).read_bytes(), name
                )
            with (path / "preferences.csv").open() as f:
                choices = {a["name"]: a for a in csv.DictReader(f)}
            self.assertEqual(choices["plus20"]["success_loss"], "0")
            self.assertEqual(choices["plus20"]["success_gain"], "0")
            self.assertGreater(float(choices["plus05"]["change_pct"]), 5.0)

    def test_reference_simulation(self):
        rotation.build()
        for k in ("apple", "ball"):
            r = rotation.evaluate((k, 7100027, "shift"), check=True)
            self.assertEqual(list(r["branches"]), ["0"])
            self.assertEqual(
                rotation.evaluate(next(rotation.cases(k, "test")), model=saved(k)),
                policy.read(ROOT, k, "live")[0],
            )
