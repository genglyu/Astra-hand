"""Offline snapshots, including two identical current authorization facts."""

import unittest

from thumb_slots_guard import CASES, sample, seal, slot


class TimingGuard(unittest.TestCase):
    def test_guard_seals_and_coverage(self):
        for key, tick, *_ in CASES:
            packet, _ = sample(key, tick)
            first = packet["first"]
            current = seal(packet["intent"])
            self.assertEqual(first["current"], current)
            self.assertEqual(
                first["coverage"]["authority"]["seal"],
                seal({"guard": "authority", "intent": current}),
            )
            self.assertIsNone(packet["actual"])
            self.assertEqual(packet["watch"], [])
            self.assertEqual(
                first["authority"], "fail" if key == "withdrawn" else "pass"
            )
            self.assertEqual(first["facts"]["cue"]["state"], "pass")

    def test_stamp_identity_membership_and_consumption(self):
        for case, k, grade in (
            ("first", 0, "pass"),
            ("second", 20, "pass"),
            ("interior", 10, "fail"),
            ("old_offer", 0, "fail"),
            ("other_tick", 10, "fail"),
            ("already_chosen", 20, "fail"),
            ("missing_choice", 0, "unknown"),
            ("phase_unknown", 20, "unknown"),
        ):
            packet, values = sample(case, k)
            self.assertEqual(slot(**values), grade)
            self.assertEqual(packet["first"]["facts"]["slot"]["state"], grade)
        self.assertNotIn("slot", sample("time_only", 10)[0]["intent"]["requirements"])

    def test_moving_the_origin_or_coercing_a_boolean_cannot_select_slot_zero(self):
        _, d = sample("first", 0)
        d["local"]["phase_origin_ns"] = "1"
        self.assertEqual(slot(**d), "fail")
        _, d = sample("first", 0)
        d["cue"]["ms"] = False
        self.assertEqual(slot(**d), "fail")


if __name__ == "__main__":
    unittest.main()
