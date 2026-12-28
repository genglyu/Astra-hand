"""Sensor-side segmentation and independent event scoring for fixed policy logs."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT / "outputs/v5"
MESA = ROOT / ".cache/vision/transfer"
OUT = ROOT / "reports/vision/handover"
GROUPS = {
    "grips": ("grips/nominal", "grips/random"),
    "corners": ("corner_spin/base", "corner_spin/guard"),
    "sweep": ("sweep/planned",),
    "recovery": ("recovery/frozen",),
}
EXPECTED = {"grips": 96, "corners": 48, "sweep": 192, "recovery": 96}
ACTOR = ROOT / "models/desk_spin.npz"
SENSE = ROOT / "models/turn_sense.npz"
END = 3360


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def dump(file, result):
    OUT.mkdir(exist_ok=True, parents=True)
    file.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def csv_rows(file, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


def paths(scope):
    name = scope.removeprefix("mesa_")
    root = MESA if name != scope else ORIGINAL
    return [root / path for path in GROUPS[name]]


def validate(folder, scope):
    proto = json.loads((folder / "protocol.json").read_text())
    assert proto["actor"] == digest(ACTOR) and proto["observer"] == digest(SENSE)
    assert proto["pick"] == digest(ROOT / "models/pinch.npz")
    assert proto["carry_prior"] == digest(ROOT / "models/carry_prior.npz")
    assert not proto["binary"] and proto["guidance"] == "predict"
    assert proto["isolated_planner"] and proto["policy"] == "adaptive"
    assert not proto.get("probe_load") and not proto["moving"]
    assert proto["attempts"] == 3 and proto["pickups"] == 3
    if scope == "mesa_recovery":

        def canonical(value):
            source = json.dumps(
                value, sort_keys=True, allow_nan=False, separators=(",", ":")
            )
            return hashlib.sha256(source.encode()).hexdigest()

        assert proto["seed"] == 69129517 and proto["grip_seed"] == 69129518
        assert (
            canonical(proto["cases"])
            == "cdabcd00136ac86e81ef24501dda05b5d85b6a7787004f6ecff96e7acd53e228"
        )
        assert (
            canonical(proto["grip_delta_mm_deg"])
            == "ed723e64467cb74f429c8c13c367f99d511bafda0b9521b7d2daee9918835f1d"
        )
    if scope.endswith("sweep"):
        assert (
            proto["case_file"]
            == "2054b166cf8d7a053d9033ed0f8ee1aa25aa0c8f6afcab8ee5589fddb2a6e895"
        )
        assert proto["seed"] == 39103381 and proto["grip_seed"] == 39103383
        assert proto["landing_audit"] and proto["edge_guard"]
        assert not proto["stop_on_confidence"]
    else:
        assert proto["stop_on_confidence"]
    rows = read_rows(folder / "results.jsonl")
    assert len(rows) == EXPECTED[scope.removeprefix("mesa_")]
    assert [r["id"] for r in rows] == list(range(len(rows)))
    assert [r["case"] for r in rows] == proto["cases"]
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        left, right = a["case"], b["case"]
        assert (left["sign"], right["sign"]) == (-1, 1)
        assert (
            left | {"sign": 1, "z": [left["z"][0], -left["z"][1], left["z"][2]]}
            == right
        )
    if "grip_delta_mm_deg" in proto:
        assert len(proto["grip_delta_mm_deg"]) == len(rows) // 2
    return proto, rows


@dataclass(frozen=True)
class Spin:
    index: int
    segment: int
    turn: int
    event: dict
    prior_hold: int
    complete: bool

    @property
    def first(self):
        return self.turn == 0

    @property
    def start(self):
        return self.event["t"] + self.event["probe_ms"]

    @property
    def end(self):
        return self.start + END


def split(events, elapsed):
    """A previous belief is legal only within a continuous retained chain.

    No physical positions, outcomes, world-side ballast, dropped-object audit
    or future events decide a reset. Reject an inconsistent history instead of
    silently attaching an earlier estimate to an unrelated grasp.
    """
    out = []
    segment = turn = -1
    held = -1
    for i, e in enumerate(events):
        if e["state"] == "held":
            held = e["t"]
        if e["state"] != "spin":
            continue
        if i == 0 or e["side"] not in (0, 1) or e["direction"] not in (-1, 1):
            raise ValueError("Spin without a valid handover")
        last = events[i - 1]
        if e["probe_ms"] == 80:
            if last["state"] != "transfer" or any(
                e[k] != last[k] for k in ("side", "direction")
            ):
                raise ValueError("Fresh probe without a corresponding transfer")
            segment += 1
            turn = 0
        elif e["probe_ms"] == 0:
            if not out or last["state"] != "retained" or last["t"] != e["t"]:
                raise ValueError("Repeat without uninterrupted retention")
            prev = out[-1]
            if not prev.complete or not prev.event["retained"] or prev.end != e["t"]:
                raise ValueError("Repeat after loss or a gap")
            if any(e[k] != prev.event[k] for k in ("side", "direction")):
                raise ValueError(
                    "Previous estimate belongs to a different hand or axial frame"
                )
            if "before" in e and prev.event["after"] != e["before"]:
                raise ValueError("Unexpected inherited estimate")
            turn += 1
        else:
            raise ValueError("Unknown probe length")
        complete = e["t"] + e["probe_ms"] + END <= elapsed and all(
            k in e
            for k in (
                "before",
                "after",
                "retained",
                "forecast",
                "readable",
                "probe_valid",
            )
        )
        if complete:
            assert np.isfinite([e["before"], e["after"]]).all()
            if turn:
                assert e["before"] == e["after"]
            assert e["received"] == (86 if not turn else 84)
        out.append(Spin(len(out), segment, turn, e, held, complete))
    return out


def actor_reading(section):
    """Two event-level proxy readings. They do not implement PropertyMemory."""
    if not section.first or not section.complete:
        raise ValueError("Expected an observed fresh probe")
    e = section.event
    first = np.asarray(e["before"][:3], float)
    second = np.asarray(e["after"][:3], float)
    # d0 has a reading if at least two of the three probe images were usable.
    # A change in d1 is positive evidence of an update, since the controller
    # returns d0 unchanged when fewer than five revolution images were good.
    # Never use the full-round image count to issue an earlier estimate.
    valid0 = e["probe_valid"] >= 2
    valid1 = valid0 or e["before"] != e["after"]
    order = e["direction"]
    first[1] *= order
    second[1] *= order
    return ((first, valid0), (second, valid1))


def sign_of(reading):
    value, valid = reading
    return int(np.sign(value[1])) if valid and abs(value[1]) >= 6 else 0


def grade(row, section):
    """Offline score up to this decision, using verified holds when available."""
    label = row["spin"][section.index]
    audit = row.get("landing_audit")
    if audit is None:
        held = row["transferred"]
    else:
        held = section.prior_hold in audit["verified_holds_ms"]
    local = bool(label["success"])
    prefix = held and label["prefix_safe"]
    return local, bool(prefix)


def decision(row, spins, index):
    if index is None:
        return {
            k: 0
            for k in (
                "round",
                "wrong_local",
                "prior_invalid",
                "confirmed",
                "both_invalid",
            )
        }
    local, prefix = grade(row, spins[index])
    return {
        "round": index + 1,
        "wrong_local": int(not local),
        "prior_invalid": int(local and not prefix),
        "both_invalid": int(not local and not prefix),
        "confirmed": int(local and prefix),
    }


def count_decisions(records):
    call = np.array([r["round"] > 0 for r in records])
    result = {
        field: sum(r[field] for r in records)
        for field in ("wrong_local", "prior_invalid", "confirmed")
    }
    result["both_invalid"] = sum(r["both_invalid"] for r in records)
    result.update(called=int(call.sum()), no_call=int((~call).sum()))
    assert (
        sum(result[k] for k in ("wrong_local", "prior_invalid", "confirmed"))
        == result["called"]
    )
    return result


class Pairs:
    """One resampled unit keeps the same scene, both signs and all repeats."""

    def __init__(self, rows):
        self.n = len(rows)
        self.group = np.array([r["case"]["group"] for r in rows])
        self.pairs = np.arange(self.n).reshape(-1, 2)
        rng = np.random.default_rng(6924921)
        k = self.group[::2]
        blocks = []
        for g in dict.fromkeys(k.tolist()):
            idx = np.flatnonzero(k == g)
            blocks.append(rng.choice(idx, size=(6000, len(idx))))
        self.draw = self.pairs[np.concatenate(blocks, axis=1)].reshape(6000, -1)

    def delta(self, before, after, ok=None, scale=100.0):
        a, b = np.asarray(before, float), np.asarray(after, float)
        keep = np.ones(self.n, bool) if ok is None else np.asarray(ok, bool)
        if not keep.any():
            return None
        diff = np.where(keep, scale * (b - a), 0)
        n = keep[self.draw].sum(1)
        estimates = diff[self.draw].sum(1)[n > 0] / n[n > 0]
        return np.round(
            [diff.sum() / keep.sum(), *np.quantile(estimates, [0.025, 0.975])], 5
        ).tolist()
