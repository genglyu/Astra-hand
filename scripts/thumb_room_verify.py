"""Read-only reconstruction of the search, selections, tables and Learning checks.

No rendering, robot commands or physics simulation. Raw trials and archived
learning inputs remain unchanged. The Rust Learning 1 checker runs offline.
"""

import argparse
import io
import json
import shutil
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from thumb_room_census import SUBSTEPS
from thumb_room_compact import export
from thumb_room_contact import summarize as contact
from thumb_room_evidence import summarize
from thumb_room_exchange import summarize as exchange
from thumb_room_grid import STAGES, dataset, load
from thumb_room_impulse import summarize as impulse
from thumb_room_information import analyze
from thumb_room_learning import record
from thumb_room_live import check_all
from thumb_room_page import payload, render
from thumb_room_policy import fit
from thumb_room_rank import select
from thumb_room_refine import summarize as refine
from thumb_room_search import GENERATIONS, balanced, evolve, probes
from thumb_room_sim import EFFECTS, HANDOFF, STEPS, earlier
from thumb_room_stress import summarize as stress
from thumb_room_warning import summarize as warnings

REPORT = Path(__file__).resolve().parents[1] / "reports/pen/thumb_room"
PREP = ("search.npz", "pilot.npz", "rank_pose.npz", "rank_room.npz")
SOURCE = (
    *PREP,
    "camera.json",
    *(f"starts_{sub}.csv" for sub in SUBSTEPS),
    *(f"{stage}.npz" for stage in STAGES),
    "live.csv",
    "live_nominee.csv",
    "examples.csv",
    "stress.npz",
    "exchange.npz",
    "refine.npz",
    "contact.npz",
    "impulse.npz",
)
OUTPUT = (
    "preparations.json",
    "policy.json",
    "choices.csv",
    "results.csv",
    "paired.csv",
    "matched.csv",
    "criteria.csv",
    "barriers.csv",
    "resolution.csv",
    "sensors.csv",
    "rank_ability.csv",
    "feedback.csv",
    "crossed.csv",
    "stress.csv",
    "exchange.csv",
    "refine.csv",
    "contact.csv",
    "impulse.csv",
    "warnings.csv",
    "reversion.csv",
    "routing.csv",
    "learning.json",
    "retention.csv",
    "picker_data.rs",
    "compact.json",
    "index.html",
)


def search(folder, tmp):
    data = load(folder / "pilot.npz")
    cases = earlier("practice")
    chosen = [cases[i][0] for i in balanced(cases, 12, 403)]
    for k, v in {
        "seeds": [(c[0], c[3]) for c in chosen],
        "params": probes(),
        "fingers": [1, 3, 5],
        "offsets": STEPS,
        "keys": HANDOFF,
        "effects": EFFECTS,
    }.items():
        np.testing.assert_array_equal(data[k], v)
    # Unpack all generations into a scratch directory. Replaying CMA-ES with
    # these inputs checks every proposed parameter and its practice cohort.
    trials = load(folder / "search.npz")
    for kind in ("pose", "room"):
        for i in range(GENERATIONS):
            prefix = f"{kind}_{i}_"
            fields = (
                "params",
                "valid",
                "keys",
                "effects",
                "seeds",
                "hand",
                "fingers",
                "grid",
            )
            values = {k: trials.pop(prefix + k) for k in fields}
            count = len(values["valid"])
            assert values["hand"].shape == (12, count, len(HANDOFF))
            if kind == "room":
                assert values["grid"].shape == (12, count, 3, 3, len(EFFECTS))
            else:
                assert not values["grid"].size
            np.savez(tmp / f"{kind}_{i:02}.npz", **values)
        with redirect_stdout(io.StringIO()):
            evolve(tmp, 1, kind)
    assert not trials
    select(tmp)
    compare(folder, tmp, "preparations.json")


def compare(folder, tmp, filename):
    if (folder / filename).read_bytes() != (tmp / filename).read_bytes():
        raise ValueError(f"changed result: {filename}")


def verify(folder, prep_only=False):
    if not __debug__:
        raise RuntimeError("requires assertions")
    with tempfile.TemporaryDirectory(prefix="room-check-") as root:
        tmp = Path(root)
        for name in PREP if prep_only else SOURCE:
            shutil.copyfile(folder / name, tmp / name)
        search(folder, tmp)
        if prep_only:
            return
        fit(tmp)
        compare(folder, tmp, "policy.json")
        camera = json.loads((tmp / "camera.json").read_text())
        c, old = earlier("practice")[0]
        assert c[0] == camera["seed"]
        np.testing.assert_array_equal(json.loads(old["x"])[-21:-17], camera["features"])
        dev = set(dataset(tmp, "practice")["seed"]) | set(
            dataset(tmp, "calibration")["seed"]
        )
        new = set(dataset(tmp, "assessment")["seed"])
        assert not dev & new and min(new) >= 6300000 and max(new) < 6304800
        summarize(tmp, tmp)
        analyze(tmp, tmp)
        stress(tmp, tmp)
        exchange(tmp, tmp)
        refine(tmp, tmp)
        contact(tmp, tmp)
        impulse(tmp, tmp)
        warnings(tmp, tmp)
        export(tmp, tmp)
        check_all(tmp)
        check_all(tmp, nominee=True)
        record(tmp, tmp, verified=True)
        render(payload(tmp), tmp)
        for name in OUTPUT:
            compare(folder, tmp, name)
        print("identical", len(OUTPUT), "derived files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=REPORT)
    p.add_argument("--prep-only", action="store_true")
    a = p.parse_args()
    verify(a.folder, a.prep_only)
