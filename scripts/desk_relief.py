"""Fixed, independent replication of the observed grip relief effect."""

import argparse
import json
from pathlib import Path

import numpy as np
from desk_landing import digest
from pen_protocol import checksum, dump
from pick_check import cases
from pick_world import OUT, ROOT

SEED = 39103561
SIZES = {"hardware": 64, "recovery": 16}
RUNS = ("relief/adaptive", "relief/relieve")
CONFIGURATION = "555c33c2cd791a791cfbe2a96ffde8570c50bf4e4bae8041f59f6e772f980810"
CORRECTION = "c253fc933efcf53d47b253e09e6be66442233d1da30dae1e20a38e2aeff0905f"


def check_frozen(file):
    assert checksum(file) == CONFIGURATION
    assert checksum(Path(__file__).with_name("pass_delay.py")) == CORRECTION
    assert (
        checksum(ROOT / "models/desk_spin.npz")
        == "c4d8fb9ee026b9b9f8b17f3d53123c87f9ca5a515f497bf71685878a2501defe"
    )
    assert (
        checksum(ROOT / "models/turn_sense.npz")
        == "8fb2ad4b79345347053e210676dca39e1dc97c9ad01491cb3fcf7524c8ddb42f"
    )


def onset(row, q, u):
    """Called only after scoring. The first 80 ms contain no relief command."""
    first = next((e for e in row["events"] if e["state"] == "spin"), None)
    t = row["elapsed_ms"]
    if first:
        # Keep the inter-arm comparison at the first possible divergence,
        # even when a later timing experiment explicitly holds another frame.
        assert first["probe_ms"] == 80 or (
            first["probe_ms"] == 120 and first["probe_timing"]["mode"] == "hold"
        )
        t = min(t, first["t"] + 80)
    assert 0 < t <= row["elapsed_ms"]
    return {
        "ms": t,
        "motor_sha256": digest(u[:t]),
        "position_sha256": digest(q[: t + 1]),
    }


def verify(row, folder):
    case = row["case"]
    path = folder / f"{case['group']}_{case['pair']}_{case['sign']:+d}.npz"
    obs = row["onset_audit"]
    assert 0 < obs["ms"] <= row["elapsed_ms"]
    if path.exists():
        with np.load(path, allow_pickle=False) as src:
            assert obs == onset(row, src["q"], src["u"])


def compare_onset(original, candidate):
    assert [r["case"] for r in original] == [r["case"] for r in candidate]
    ids = [
        a["id"]
        for a, b in zip(original, candidate, strict=True)
        if a["onset_audit"] != b["onset_audit"]
    ]
    return {
        "n": len(original),
        "identical_prefix": len(original) - len(ids),
        "mismatched_ids": ids,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification must be enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT / "relief/cases.json")
    opt = p.parse_args()
    rows = cases(SEED, SIZES)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    if opt.out.exists():
        if json.loads(opt.out.read_text()) != rows:
            raise FileExistsError(opt.out)
    else:
        dump(opt.out, rows)
    check_frozen(opt.out)
