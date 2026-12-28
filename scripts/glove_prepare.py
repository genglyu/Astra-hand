"""Materialize the same 18 synthetic bench fits on a clean checkout."""

import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from glove_bench import synthesize
from glove_compact import checked_profile
from glove_cross import digest
from glove_mixed import BASE, PROBE, SEED, N, mixed_hand
from glove_mixed_load import identify
from hand import ROOT

CATALOG = ROOT / "models/glove/bench_fingerprints.json"


def verify(path, row):
    law = checked_profile(path)
    if (
        identify(law) != row["fit"]
        or digest(*(law[k] for k in sorted(law))) != row["full_fit"]
    ):
        raise ValueError(
            f"{path} does not match the frozen evaluation. Preserving the existing file."
        )


def prepare(item):
    base, row, check = item
    unit = row["unit"]
    plant = mixed_hand(unit)
    if identify(plant) != row["plant"]:
        raise ValueError(f"Changed hand {unit}")
    target = base / f"unit_{unit:02}" / "chosen.npz"
    status = "verified"
    if not check and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp)
            synthesize(stage, SEED + unit, bench=plant, selection=PROBE)
            source = stage / "chosen.npz"
            verify(source, row)
            try:
                # Atomic create, never overwrite another local calibration.
                os.link(source, target)
                status = "created"
            except FileExistsError:
                pass
    verify(target, row)
    return unit, status, row["fit"]


def main(o):
    rows = json.loads(CATALOG.read_text())
    if [x["unit"] for x in rows] != list(range(N)):
        raise ValueError("Unexpected calibration inventory")
    items = [(o.out, x, o.check) for x in rows]
    with get_context("spawn").Pool(o.jobs) as pool:
        for unit, status, sha in pool.imap(prepare, items):
            print(f"{unit:02} {status} {sha}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
