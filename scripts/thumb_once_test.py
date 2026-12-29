"""Check one actual exposure per policy, shared prefixes and held-out pair alignment."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import unittest

import hand
import numpy as np
from thumb_once import decide, load
from thumb_once_camera import Camera, exposure
from thumb_once_stats import audit, read
from thumb_trials import trial


class OnceTest(unittest.TestCase):
    def test_no_detection(self):
        actions, rules = load()
        np.testing.assert_array_equal(
            decide(np.zeros((488, 620, 3), np.uint8), actions, rules["C"]), actions[0]
        )

    def test_samples(self):
        root = hand.ROOT / "reports/pen/thumb_once"
        frames = read(root)
        audit(frames, False)
        audit(read(root / "pilot"), True)
        self.assertEqual(len(frames), 3 + 128 * 11)
        actions, rules = load()
        cam = Camera()
        try:
            for group, sub, seed in [
                ("still", 1, 0),
                ("still", 2, 0),
                ("still", 4, 0),
                ("draft", 1, 834810),
                ("mix", 1, 834700),
            ]:
                with self.subTest(group=group, seed=seed, sub=sub):
                    seen = []

                    def snap(q, seed=seed, seen=seen):
                        image = exposure(cam, q, seed)
                        seen.append(decide(image, actions, rules["C"]))
                        return seen[0]

                    spec = ("refined", group, seed, sub, -1)
                    row, path = trial(spec, True, camera=snap)
                    _, base = trial(spec, True)
                    self.assertEqual(len(seen), 1)
                    np.testing.assert_array_equal(
                        path["q"][: 360 * sub + 1], base["q"][: 360 * sub + 1]
                    )
                    ref = frames[group, sub, seed]["C"]
                    np.testing.assert_array_equal(seen[0], actions[int(ref["action"])])
                    for key in (
                        "passed",
                        "degrees",
                        "caught_share",
                        "safe",
                        "turn",
                        "solo",
                        "stable",
                    ):
                        self.assertEqual(row[key], float(ref[key]))
                    if group == "still":
                        self.assertEqual(row["passed"], 1)
        finally:
            cam.renderer.close()


if __name__ == "__main__":
    unittest.main()
