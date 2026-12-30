"""Recompute selection, held-out decisions and supplemental cue evidence read-only."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_fit import sha
from thumb_defer_sim import data
from thumb_defer_source import DEST as DEFER
from thumb_room_census import SUBSTEPS
from thumb_signal_evidence import FILES, main
from thumb_signal_practice import practice
from thumb_signal_trials import DEST, branch, frozen, worklist


def test(folder, parent, physics):
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    report = json.loads((folder / "summary.json").read_text())
    assert report["hashes"] == {name: sha(folder / name) for name in FILES}
    practice(folder, parent, 1, verify=True)
    with tempfile.TemporaryDirectory(prefix="signal-") as tmp:
        out = Path(tmp)
        main(folder, out)
        for name in ("summary.json", "by_cue.csv", "per_start.csv", "capability.json"):
            if (folder / name).read_bytes() != (out / name).read_bytes():
                raise ValueError(("not identical", name))
            print("identical", name, flush=True)
    if physics:
        params = frozen(folder)
        for phase in ("cues", "inner"):
            pairs, times = worklist(folder, phase == "inner")
            d = data(folder / (phase + ".npz"))
            for sub in SUBSTEPS:
                indexes = np.flatnonzero(d["sub"] == sub)
                if not len(indexes):
                    continue
                k = indexes[len(indexes) // 2]
                item = branch((pairs[k], times, params))
                for key, value in item.items():
                    np.testing.assert_array_equal(value, d[key][k])
                print("reproduced", phase, sub, pairs[k][0][0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--parent", type=Path, default=DEFER)
    p.add_argument("--physics", action="store_true")
    a = p.parse_args()
    test(a.folder, a.parent, a.physics)
