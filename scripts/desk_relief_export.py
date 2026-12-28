"""Extract chronological relief replay windows from independently audited runs.

Only this preparation step inspects archives and simulation records. Prediction
and verification run as a separate process with a NumPy-only dependency.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from hand_runtime import FORECAST
from pass_policy import END, FRAME, LAG, PROBE
from pen_protocol import checksum, dump
from pick_world import MOTORS, OUT


def ramp(request):
    """Find the complete 360 ms opening after the folded-hand hold."""
    change = np.max(np.abs(np.diff(request, axis=0)), axis=1) > 1e-12
    edge = np.flatnonzero(change) + 1
    parts = np.split(edge, np.flatnonzero(np.diff(edge) > 1) + 1)
    if len(parts) == 0 or len(parts[-1]) != 360:
        raise ValueError("Opening ramp is missing or truncated")
    start = int(parts[-1][0])
    if start < 100 or np.any(change[start - 100 : start - 1]):
        raise ValueError("Missing folded-hand plateau")
    return start


def extract(row, z):
    turns = [e for e in row["events"] if e["state"] == "spin"]
    if not turns:
        return None
    turn = turns[0]
    transfer = [
        e for e in row["events"] if e["state"] == "transfer" and e["t"] < turn["t"]
    ][-1]
    hold = turn.get("probe_timing", {}).get("mode") == "hold"
    probe = PROBE + FRAME if hold else PROBE
    assert transfer["approved"] and turn["probe_ms"] == probe
    assert (
        transfer["side"] == turn["side"] and turn["direction"] == transfer["direction"]
    )
    b = MOTORS[turn["side"]]
    request = z["demand"][:, b]
    angle = z["encoders"][:, b]
    grip = transfer["let_go"] - transfer["tighten_ms"]
    start = transfer["t"] + ramp(request[transfer["t"] : grip])
    begin = turn["t"]
    end = begin + probe + END
    exposure = z["close_t"] - begin
    capture = (exposure >= -LAG) & (exposure + LAG < end - begin)
    assert start + 360 <= grip < begin and end <= len(angle)
    np.testing.assert_array_equal(
        exposure[capture], np.arange(0, probe + END, FRAME) - LAG
    )
    inputs = {
        "direction": turn["direction"],
        "opening_request": request[start : start + 360],
        "opening_angles": angle[start : start + 360],
        "exposure_ms": exposure[capture],
        "near_rgb": z["close_rgb"][capture],
        "angles": angle[begin:end],
    }
    expected = {
        "response": [transfer["response_ms"], transfer["excess_ms"]],
        "commands": request[begin:end],
        "state": [turn["before"], turn["after"]],
        "calibration": [
            turn["calibration"][key]
            for key in ("advance_ms", "relief_mrad", "relief_ms")
        ],
        "forecast": [turn["forecast"][key] for key in (*FORECAST, "approved")],
    }
    return start, begin, inputs, expected


def export(root, batch):
    source = root / batch / "relieve"
    target = root / batch / "relieve_device"
    target.mkdir(parents=True, exist_ok=True)
    audit = json.loads((source / "audit.json").read_text())
    rows = {r["id"]: r for r in map(json.loads, (source / "results.jsonl").open())}
    assert audit["protocol_sha256"] == checksum(source / "protocol.json")
    files = audit["cases"]
    assert len(files) == (10 if batch == "response" else 4)
    assert {r["id"] for r in files} == {
        i for i, row in rows.items() if row["case"]["pair"] == 0
    }
    manifest = {
        "batch": batch,
        "protocol_sha256": audit["protocol_sha256"],
        "audit_sha256": checksum(source / "audit.json"),
        "archives": [],
    }
    for n, item in enumerate(files):
        row = rows[item["id"]]
        file = source / item["archive"]
        assert checksum(file) == item["sha256"] and not any(item["max_error"].values())
        entry = {k: item[k] for k in ("id", "archive", "sha256")}
        manifest["archives"].append(entry)
        with np.load(file, allow_pickle=False) as z:
            result = extract(row, z)
        if result is None:
            entry["status"] = "no_spin"
            continue
        start, begin, inputs, expected = result
        entry.update(status="first_spin", opening_ms=start, spin_ms=begin)
        for group, data in (("sensors", inputs), ("expected", expected)):
            dst = target / f"{group}_{n}.npz"
            np.savez_compressed(dst, **data)
            entry[f"{group}_sha256"] = checksum(dst)
    dump(target / "manifest.json", manifest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Export verification must be enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("batch", choices=("response", "relief"))
    opts = parser.parse_args()
    export(opts.root, opts.batch)
