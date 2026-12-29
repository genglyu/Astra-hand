"""Exact policy compilation on and just across every cut, including ties."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from thumb_room_compact import compare, floor32, generate, reduce_rows
from thumb_room_test import fixture


def sample():
    model = fixture()
    forest = []
    for i in range(4):
        # The first two trees share one test. Most leaf tuples are infeasible.
        a = np.eye(35)[i] * 2
        b = np.eye(35)[i + 8] * 2
        forest.append([[1 + i // 2, 0.33, 2], [-1, *a], [-1, *b]])
    model["compact"] = {"width": 12, "forest": forest}
    return model


class Compact(unittest.TestCase):
    def test_casting_an_input_preserves_the_double_split(self):
        for c in [0.33, -0.33, 0.0, 0.001, -0.001, 125.1304, 398.5]:
            f = floor32(c)
            self.assertLessEqual(float(f), c)
            self.assertGreater(float(np.nextafter(f, np.float32(np.inf))), c)

    def test_merging_suffixes_is_exact(self):
        matrix = np.arange(8**4).reshape((8,) * 4) % 7
        size, _, _, _ = reduce_rows(matrix)
        self.assertLess(size, matrix.size)
        _, report, _ = generate(sample())
        self.assertEqual(report["tuples"], 16)
        self.assertEqual(report["feasible_float32"], 4)
        # First maximum wins. Across the four feasible combinations the
        # winners are 0, 0, 2 and 8, including ties between tree scores.
        self.assertEqual(report["distinct_choices"], 3)

    def test_changed_dependency_requires_a_new_interface(self):
        m = sample()
        m["compact"]["forest"][0][0][0] = 5
        with self.assertRaises(ValueError):
            generate(m)

    @unittest.skipUnless(shutil.which("rustc"), "use the local Rust toolchain")
    def test_no_std_picker(self):
        m = sample()
        src, report, pts = generate(m)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload.rs"
            path.write_text(src)
            result = compare(m, path, report, pts)
        self.assertEqual(result["rejected_nonfinite"], 36)
        self.assertEqual(result["verified_inputs"], 16)


if __name__ == "__main__":
    unittest.main()
