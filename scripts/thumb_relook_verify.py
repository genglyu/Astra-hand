"""Reproduce summary tables and two Weftlark review records without live control."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = {
    "exam": "confirmation",
    "audit": "sensitivity recognition rust_summary",
    "deadline": "deadline",
    "evidence": "effect process overlap pathways",
    "cue": "cue",
    "motor": "motor",
    "handover": "handover_summary options_summary",
    "fresh": "fresh",
    "value": "value",
    "signal": "signal",
    "tolerance": "tolerance tolerance_mixing",
    "pair": "pair_summary pair_choices pair_effects",
    "information": "information",
    "bridge": "sampling.json",
    "learning": "learning.json",
}


def verify(folder):
    outputs = {
        x if x.endswith(".json") else x + ".csv"
        for fields in TABLES.values()
        for x in fields.split()
    }
    with tempfile.TemporaryDirectory(prefix="thumb-relook-") as tmp:
        d = Path(tmp)
        for f in folder.iterdir():
            if (
                f.suffix in (".csv", ".npz", ".json")
                and f.name not in outputs
                and f.name != "pair_live.csv"
            ):
                shutil.copyfile(f, d / f.name)
        for job in TABLES:
            subprocess.run(
                [sys.executable, "-B", HERE / f"thumb_relook_{job}.py", d],
                stdout=subprocess.DEVNULL,
                check=True,
            )
        for name in sorted(outputs):
            if (folder / name).read_bytes() != (d / name).read_bytes():
                raise ValueError(f"changed summary: {name}")
    print("Reproduced", len(outputs), "tables and review records")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "folder", nargs="?", type=Path, default=HERE.parent / "reports/pen/thumb_relook"
    )
    verify(p.parse_args().folder)
