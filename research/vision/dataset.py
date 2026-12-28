"""Assemble matched sensor-only inputs, physical labels and grouping metadata.

This module is for offline scoring. No function from here runs on the edge.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from observer import STEPS
from pen_protocol import checksum
from turn_bank import measured

ROOT = Path(__file__).resolve().parents[2]
DESK = ROOT / "outputs/v5/desk"
CACHE = ROOT / ".cache/vision"
REPORT = ROOT / "reports/vision"
FROZEN = ROOT / "models/turn_sense.npz"
NEW = Path(__file__).resolve().parent / "horizons.npz"


def read_rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


@dataclass
class Trials:
    cases: list
    records: list
    data: dict
    previous: np.ndarray | None = None

    def __post_init__(self):
        self.ids = np.array([item["id"] for item in self.records])
        self.index = np.array([item["index"] for item in self.records])
        self.prefix = np.array([item["prefix"] for item in self.records])
        self.z = np.stack([item["z"][:3] for item in self.records])
        self.local = self.data["success"][:, -1].astype(bool)
        self.qualified = self.prefix & self.local
        self.groups = np.array([case["group"] for case in self.cases])
        self.n = len(self.cases)
        assert self.data["q"].shape == self.data["u"].shape == (len(self.ids), STEPS, 9)
        assert self.data["px"].shape == (len(self.ids), STEPS // 2, 4)
        assert np.all(np.diff(4 * self.ids + self.index) > 0)
        assert np.all(self.index < 3)
        # Check that both signs are kept in a single group, including failures
        # with no spins. Do not assume the file order is the matched order.
        pairs = defaultdict(dict)
        for i, c in enumerate(self.cases):
            p = (c["group"], c["pair"])
            assert c["sign"] in (-1, 1) and c["sign"] not in pairs[p]
            pairs[p][c["sign"]] = i
        self.pairs = np.array([[case[-1], case[1]] for case in pairs.values()])
        assert len(self.pairs) * 2 == self.n
        assert np.array_equal(
            self.groups[self.pairs[:, 0]], self.groups[self.pairs[:, 1]]
        )
        # Every contrast samples the same paired scenes, within each stratum.
        rng = np.random.default_rng(68917)
        by_group = self.groups[self.pairs[:, 0]]
        self.boot = np.concatenate(
            [
                rng.choice(k, size=(4000, len(k)), replace=True)
                for g in np.unique(self.groups)
                if len(k := np.where(by_group == g)[0])
            ],
            axis=1,
        )
        self.draws = self.pairs[self.boot].reshape(len(self.boot), -1)

    def scatter(self, values, default=False):
        a = np.full((self.n, 3), default, dtype=np.asarray(values).dtype)
        a[self.ids, self.index] = values
        return a

    def interval(self, numerator, denominator=None):
        """Paired, group-stratified percentile interval, conditional on this fit."""
        a = np.asarray(numerator)[self.draws]
        if denominator is None:
            dist = np.nanmean(a, axis=1)
        else:
            b = np.asarray(denominator)[self.draws].sum(1)
            good = b > 0
            if not np.any(good):
                return None
            dist = a.sum(1)[good] / b[good]
        return np.round(np.nanquantile(dist, [0.025, 0.975]), 5).tolist()


def desk():
    proto = json.loads((DESK / "protocol.json").read_text())
    assert proto["actor"] == checksum(ROOT / "models/desk_spin.npz")
    assert proto["observer"] == checksum(FROZEN)
    assert not proto["stop_on_confidence"] and not proto["binary"]
    rows = read_rows(DESK / "results.jsonl")
    assert len(rows) == 640 and [r["case"] for r in rows] == proto["cases"]
    files = sorted((DESK / "samples").glob("*.npz"))
    with np.load(DESK.parent / "forecast/forecasts.npz") as z:
        assert [f.stem for f in files] == z["trial"].tolist()
        previous = z["t_plus_20"]
    saved = read_rows(DESK.parent / "forecast/estimates.jsonl")
    assert len(files) == len(saved) == sum(len(r["spin"]) for r in rows)
    data = measured(files)
    records = []
    for j, (file, e) in enumerate(zip(files, saved, strict=True)):
        i, k = map(int, file.stem.split("_"))
        row = rows[i]
        assert row["id"] == i == e["id"] and k + 1 == e["attempt"]
        s = row["spin"][k]
        assert s["success"] == e["passed"] == bool(data["success"][j, -1])
        event = [t for t in row["events"] if t["state"] == "spin"][k]
        z = np.array(row["case"]["z"]) * [1, event["direction"], 1]
        # Only the old baseline reads its logged retention bit, which was
        # computed with a simulated velocity channel in the source experiment.
        records.append(
            {
                "id": i,
                "index": k,
                "z": z,
                "prefix": s["prefix_safe"] and row["transferred"],
                "reasons": s["reasons"],
                "upstream": row["violations_ms"],
                "logged_hold": e["retained"],
                "logged_stop": e["approved"],
            }
        )
    return Trials(proto["cases"], records, data, previous)


def closed(mode):
    source = CACHE / "closed"
    proto = json.loads((source / "protocol.json").read_text())
    assert proto["actor"] == checksum(ROOT / "models/desk_spin.npz")
    assert proto["script"] == checksum(Path(__file__).parent / "closed_loop.py")
    all_rows = read_rows(source / "results.jsonl")
    assert len(all_rows) == len(proto["cases"]) * 2 * len(proto["modes"])
    rows, records, fields = [], [], defaultdict(list)
    for i, item in enumerate(all_rows):
        if item["mode"] != mode:
            continue
        with np.load(source / f"{i:04d}.npz") as d:
            assert item == json.loads(str(d["meta"]))
            for key in d.files:
                if key != "meta":
                    fields[key].append(d[key])
        idx = len(rows)
        rows.append(item)
        for k, r in enumerate(item["rows"]):
            records.append(
                {
                    "id": idx,
                    "index": k,
                    "z": item["z"],
                    "prefix": r["prefix_safe"],
                    "reasons": r["reasons"],
                }
            )
    data = {k: np.concatenate(v) for k, v in fields.items()}
    assert len(rows) == 120
    return Trials(rows, records, data)
