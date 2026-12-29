import unittest
from dataclasses import replace

from .window import Evidence, Window, check_window


class WindowTests(unittest.TestCase):
    def test_local_timing(self):
        for resource, stream in (("hand", "encoder"), ("base", "odometry")):
            req = Window(resource, 7, 1, 100, 120)
            sample = Evidence(stream, 7, 95, 100, 20)
            opts = {
                "resource": resource,
                "generation": 7,
                "last_sequence": 0,
                "now_ns": 100,
                "effect_end_ns": 114,
                "required": frozenset([stream]),
                "evidence": (sample,),
            }
            check_window(req, **opts)
            for bad in (
                {"last_sequence": 1},
                {"generation": 8},
                {"effect_end_ns": 115},
                {"effect_end_ns": 100},
                {"evidence": ()},
                {"evidence": (sample, sample)},
                {"evidence": (replace(sample, arrival_ns=101),)},
                {"evidence": (replace(sample, generation=6),)},
                {"now_ns": float("nan")},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_window(req, **(opts | bad))
            with self.assertRaises(ValueError):
                check_window(replace(req, valid_until_ns=114), **opts)
