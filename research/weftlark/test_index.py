"""Exercise the archive mapping without a device, simulator or framework checkout."""

import re
import unittest
from collections import Counter

import build
import compare


class ArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {r["case"]: r for r in build.records(build.read(build.DESK))}

    def test_evidence_stays_offline(self):
        self.assertEqual(len(self.rows), 224)
        for r in self.rows.values():
            self.assertEqual(r["world"], "simulation")
            self.assertEqual(r["use"], "offline_analysis")
            self.assertEqual(r["weftlark_outcome"], "unknown")
            self.assertEqual(r["matched"], r["online"] and r["physical"])

    def test_two_meanings_of_confirmation(self):
        for task, expected in [("desk", (136, 16, 11, 29)), ("coin", (8, 0, 1, 23))]:
            c = Counter(
                (r["physical"], r["online"])
                for k, r in self.rows.items()
                if k.startswith(task + "/")
            )
            self.assertEqual(
                (c[True, True], c[True, False], c[False, True], c[False, False]),
                expected,
            )
        coin = self.rows["coin/slippery_coin_04"]
        self.assertTrue(coin["online"])
        self.assertFalse(coin["physical"])
        self.assertIn("prior_handoff_off_target", coin["original"]["score.failures"])
        self.assertEqual(self.rows["desk/1"]["original"]["turn_pass"], "010")
        self.assertFalse(self.rows["desk/1"]["online"])

    def test_no_history_override(self):
        row = self.rows["desk/0"]
        self.assertEqual(row["original"]["turn_pass"], "01")
        self.assertEqual(row["original"]["violations"], "other_collision")
        self.assertFalse(row["physical"])
        with self.assertRaises(ValueError):
            build.pen_record(
                {**row["original"], "id": "0", "success": "1", "confirmed": "1"}
            )

    def test_group_and_sign_are_both_required(self):
        pairs = [
            {"group": g, "pair": "0", "sign": s}
            for g in ("a", "b")
            for s in ("1", "-1")
        ]
        self.assertEqual(len(build.opposite(pairs, 2)), 4)
        with self.assertRaises(ValueError):
            build.opposite(pairs[:3] + [pairs[0]], 2)
        with self.assertRaises(ValueError):
            build.flag("unknown")

    def test_material_and_links(self):
        data = build.catalog()
        self.assertEqual(sum(bool(r.get("computed")) for r in data["studies"]), 20)
        for link in re.findall(
            r"\]\(([^)]+)\)", (build.HERE / "README.md").read_text()
        ):
            if not link.startswith("https:"):
                self.assertTrue((build.HERE / link).is_file(), link)

    def test_decisions_are_paired(self):
        self.assertEqual(compare.render(), compare.OUT.read_text())
        d = compare.dataset()
        self.assertEqual(
            sum(len(g["pairs"]) for t in d.values() for g in t.values()), 56
        )
        for group in d["pen"].values():
            p = group["pairs"]
            for side in ("a", "b"):
                c = p["两指配合"][side]
                self.assertLessEqual(c["robust"], c["ok"])
                self.assertEqual(c["n"], c["first"])
            self.assertEqual(p["推迟开始信号"]["b"]["n"], 64)
            self.assertLess(
                p["按任务收益拍摄"]["b"]["extra"], p["按任务收益拍摄"]["a"]["extra"]
            )
            self.assertEqual(p["再看一眼"]["a"], p["只增加等待"]["a"])
            self.assertEqual(p["只增加等待"]["b"], p["同刻给图"]["a"])
            self.assertEqual(p["再看一眼"]["b"], p["同刻给图"]["b"])
            self.assertEqual(
                p["复用同一帧"]["a"]["extra"], p["复用同一帧"]["b"]["extra"]
            )
        q = d["sticks"]["全部起点"]["pairs"]["逐场预测"]
        self.assertEqual((q["gain"], q["loss"]), (2, 2))
        with self.assertRaises(ValueError):
            compare.paired(q["a"], q["b"], 2, 1)
        with self.assertRaises(ValueError):
            compare.entry("invalid", 3, 2, 2, 1, 2, 0)
        k = d["ball"]["做功偏好复测"]["pairs"]["期望 20%"]
        self.assertEqual((k["gain"], k["loss"]), (0, 0))
        self.assertLess(k["b"]["work"], k["a"]["work"])


if __name__ == "__main__":
    unittest.main()
