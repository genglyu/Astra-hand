"""Check the boundary between thumb preparation and the following strike."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import thumb_relook_fit as fit
import thumb_relook_information as information
import thumb_relook_online as online
import thumb_relook_pair as pair
import thumb_relook_pair_live as live
import thumb_relook_pair_movie as movie
from thumb_pause import PHOTO
from thumb_relook_audit import rows
from thumb_relook_data import REPORT
from thumb_relook_grasp import H, regrip
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import integers, limits


class Composition(unittest.TestCase):
    def test_separable_and_coupled_estimates(self):
        p = pair.choices([0, 1, 1, -1], 1, 0)
        self.assertEqual((p["additive"], p["joint"], p["single"]), (3, 1, 1))
        p = pair.choices([0, -1, -1, 1], 0, 2)
        self.assertEqual((p["additive"], p["joint"], p["calibrated"]), (0, 3, 0))
        p = pair.choices([0, 0, 0, 0], 2, 0)
        self.assertEqual((p["additive"], p["joint"], p["calibrated"]), (0, 0, 2))
        with self.assertRaises(ValueError):
            pair.choices([0, np.nan, 1, 2], 0, 0)
        with self.assertRaises(ValueError):
            pair.proposals([0, 0, 0, 0])
        with self.assertRaises(ValueError):
            pair.compose(None, 1, 2, 5, 3)

    def test_composed_trajectories_respect_the_same_contract(self):
        lo, hi, initial, step = limits()
        for delay in (30, 180, 550):
            start = PHOTO + delay + H
            z = regrip(delay, UNIVERSAL)
            for a in pair.THUMB:
                for b in pair.INDEX:
                    thumb, index, combined = [
                        pair.compose(z, start, a, b, i) for i in (1, 2, 3)
                    ]
                    np.testing.assert_array_equal(
                        z[: start + 50], combined[: start + 50]
                    )
                    np.testing.assert_array_equal(
                        thumb[: start + 120], combined[: start + 120]
                    )
                    np.testing.assert_array_equal(
                        index[start + 120 :], combined[start + 120 :]
                    )
                    q = integers(combined).astype(np.int64)
                    np.testing.assert_array_equal(q[0], initial)
                    self.assertTrue(((q >= lo) & (q <= hi)).all())
                    self.assertTrue((np.abs(np.diff(q, axis=0)) <= step).all())

    def test_closed_prefix_and_independent_velocity_perturbations(self):
        data = fit.archive(REPORT, "test")
        c = data["cases"][58]
        with patch.object(
            online, "visual", return_value=data["first"][58].tolist()
        ) as camera:
            r = pair.replay((REPORT, c, None))
            self.assertTrue(pair.validate(c, {k: str(v) for k, v in r.items()}))
            grid = pair.sweep((c, r))
            self.assertEqual(
                [(z["variant"], z["delta"]) for z in grid],
                [(i, d) for i in range(4) for d in pair.GRID],
            )
            self.assertEqual([z["ok"] for z in grid[::3]], [0, 0, 1, 0])
            spec = {
                "model": {
                    "width": len(json.loads(r["x"])),
                    "forest": [[[-1, 0, 1, 1, -1]]],
                },
                "best": {"margin": 0},
            }
            with patch.object(pair, "policy", return_value=spec):
                for mode, which in (
                    ("pair_joint", 1),
                    ("pair_additive", 3),
                    ("pair_calibrated", 1),
                ):
                    for j, delta in enumerate(pair.GRID):
                        job = (REPORT, c, mode, delta)
                        row = live.run(job)
                        expected = (
                            {k: str(v) for k, v in r.items()},
                            {k: str(v) for k, v in grid[3 * which + j].items()},
                        )
                        live.check(job, expected, row)
            self.assertEqual(camera.call_count, 10)

    def test_information_is_only_a_diagnostic(self):
        y = np.array([True, True, False, False])
        score = np.c_[np.ones(4), y, 1 - y, np.ones(4)]
        expected = [
            [0.5, 0, 0, 0],
            [1, 0.5, 0.5, 0.5],
            [0, -0.5, -0.5, -0.5],
            [0.5, 0, 0, 0],
        ]
        np.testing.assert_array_equal(information.compare(y, score, 1), expected)
        with self.assertRaises(ValueError):
            information.compare(y[:2], score[:2], 1)
        self.assertEqual(
            rows(REPORT, "information.csv"),
            [{k: str(v) for k, v in r.items()} for r in information.summarize(REPORT)],
        )
        with np.load(REPORT / "information.npz") as z:
            self.assertEqual(z["x"].shape[1], 186)
            self.assertEqual(z["earlier"].shape[1], 12)
            self.assertFalse(np.array_equal(z["current"], z["earlier"]))
            self.assertEqual(z["seed"].min() // 10000, 628)

    def test_opposite_effects_in_matched_illustrations(self):
        items = movie.examples(REPORT)
        self.assertEqual(
            rows(REPORT, "pair_examples.csv"),
            [{k: str(v) for k, v in r.items()} for r in movie.captions(items)],
        )
        self.assertNotEqual(items[0][0][0], items[1][0][0])
        for k in ("index", "thumb"):
            self.assertEqual(items[0][1][k], items[1][1][k])
        for item, pattern in zip(items, movie.PATTERNS, strict=True):
            traces = movie.replay(item)
            self.assertEqual("".join(str(r["ok"]) for r, _, _ in traces), pattern)

    def test_pair_training_is_separate_from_assessment(self):
        self.assertEqual(
            [len(list(pair.starts(REPORT, s))) for s in pair.STAGES], [370, 348, 3609]
        )
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # The development start lists are checked against the two earlier
            # generations, without any 628 observations or assessment labels.
            for name in ("confirm_rust.csv", "confirm_fine_rust.csv", "fresh_rust.csv"):
                (d / name).symlink_to(REPORT / name)
            for key in pair.STAGES[:2]:
                for suffix in ("", "_grid"):
                    name = f"pair_{key}{suffix}.csv"
                    (d / name).symlink_to(REPORT / name)
            pair.fit(d)
            self.assertEqual(
                (d / "pair.json").read_bytes(), (REPORT / "pair.json").read_bytes()
            )
        for key, expected in zip(
            ("summary", "effects", "choices"), pair.describe(REPORT), strict=True
        ):
            self.assertEqual(
                rows(REPORT, "pair_" + key + ".csv"),
                [{k: str(v) for k, v in item.items()} for item in expected],
            )
        live.audit(REPORT)


if __name__ == "__main__":
    unittest.main()
