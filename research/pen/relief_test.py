"""Reject privileged data and incomplete optical records before replay."""

import sys
import unittest

import numpy as np
from relief_replay import FRAME, LAG, WINDOW, check_inputs


class ReplayInputs(unittest.TestCase):
    def setUp(self):
        n = WINDOW // FRAME
        self.samples = {
            "direction": np.asarray(1),
            "opening_request": np.zeros((360, 22)),
            "opening_angles": np.zeros((360, 22)),
            "angles": np.zeros((WINDOW, 22)),
            "exposure_ms": np.arange(0, WINDOW, FRAME) - LAG,
            "near_rgb": np.broadcast_to(np.uint8(0), (n, 360, 480, 3)),
        }
        check_inputs(self.samples)
        self.assertTrue({"torch", "mujoco", "scipy"}.isdisjoint(sys.modules))

    def test_closed_channel_list(self):
        for channel in ("load", "speed", "ballast", "forecast", "qpos", "force"):
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                check_inputs(self.samples | {channel: np.asarray(0)})

    def test_reject_malformed_records(self):
        for key, value in (
            ("angles", self.samples["angles"][:-1]),
            ("angles", np.full_like(self.samples["angles"], np.nan)),
            ("angles", self.samples["angles"].astype(int)),
            ("opening_request", np.zeros((359, 22))),
            ("exposure_ms", self.samples["exposure_ms"] + 1),
            ("direction", np.asarray(1.25)),
            ("near_rgb", self.samples["near_rgb"][:-1]),
        ):
            with self.subTest(channel=key), self.assertRaises(ValueError):
                check_inputs(self.samples | {key: value})


if __name__ == "__main__":
    unittest.main()
