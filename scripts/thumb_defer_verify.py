"""Read-only rebuild of clock decisions, paired effects, and Weftlark reviews."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_evidence import main
from thumb_defer_fit import sha, train
from thumb_defer_folds import learn
from thumb_defer_sim import branch, data
from thumb_defer_source import DEST, inputs
from thumb_defer_transfer import branch as diagnostic
from thumb_defer_transfer import train as retrain

RESULTS = (
    "methods.csv",
    "summary.json",
    "learning.json",
    "retention.csv",
    "window.csv",
    "small.json",
)


def physics(folder):
    """Optional sample. Runs MuJoCo from rest without rendering a camera."""
    work = inputs(folder, "test")
    d = data(folder / "test.npz")
    b = data(folder / "transfer_test.npz")
    for sub in (1, 2, 4):
        ix = np.flatnonzero(d["sub"] == sub)
        for k in (ix[0], ix[len(ix) // 2], ix[-1]):
            for table, make in ((d, branch), (b, diagnostic)):
                rebuilt = make(work[k])
                for field, values in rebuilt.items():
                    np.testing.assert_array_equal(values, table[field][k])
            print("reproduced", int(d["seed"][k]), sub, flush=True)


def verify(folder, physical=False):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    results = json.loads((folder / "summary.json").read_text())
    for file, hash_id in results["hashes"].items():
        if Path(file).name != file or sha(folder / file) != hash_id:
            raise ValueError(("different file", file))
    if (folder / "policy.json").read_bytes() != train(folder):
        raise ValueError("non-identical timing model")
    learn(folder, verify=True)
    if not (folder / "transfer.json").is_file():
        raise ValueError("no trained finger to compare")
    retrain(folder)
    with tempfile.TemporaryDirectory(prefix="defer-rebuild-") as tmp:
        out = Path(tmp)
        main(folder, out)
        for name in RESULTS:
            if (folder / name).read_bytes() != (out / name).read_bytes():
                raise ValueError(("not identical", name))
            print("identical", name, flush=True)
    if physical:
        physics(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--physics", action="store_true")
    a = p.parse_args()
    verify(a.folder, a.physics)
