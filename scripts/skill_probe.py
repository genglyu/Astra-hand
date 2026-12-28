"""Replay only the last two simultaneous exposures at a stopped return decision."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from skill_drive import Frame, Reply
from skill_entry import sha
from skill_exchange import target
from skill_fusion import angle, clear, infer
from skill_handoff import finger_ok
from skill_policy import Stop
from skill_receive import kinematic
from skill_return import Return, unpack
from skill_world import OUT


def selected(row):
    return row["outcome"].startswith(
        ("ret_align_", "ret_aim_", "ret_rim_", "ret_open_")
    )


def observations(images):
    """Do not receive any object coordinates or ground-truth contact information."""
    frames = [unpack(f) for f in images]
    evidence = []
    for f, views in zip(images, frames, strict=True):
        read, alignment, fit = infer(kinematic(), f.q, views)
        evidence.append(
            {"ms": f.t, "reading": read, "comparison": alignment, "fit": fit}
        )
    valid = clear(evidence) and all(
        not np.array_equal(frames[0][k], frames[1][k]) for k in ("right", "left")
    )
    return evidence, valid


def negatives(policy, reply, stage):
    """Re-run the decision on clean packets, then corrupt one wrist at a time."""

    def decision(packet):
        policy.log["return"] = []
        try:
            policy.observe(packet, stage)
        except Stop as exc:
            return str(exc)
        return "accepted"

    result = {"clean": decision(reply)}
    first, last = reply.frames
    for side in ("left", "right"):
        for fault in ("black", "frozen"):
            changed = replace(last, rgb=last.rgb.copy())
            view = unpack(changed)[side]
            view[:] = 0 if fault == "black" else unpack(first)[side]
            modified = replace(reply, frames=(first, changed))
            result[side + "_" + fault] = decision(modified)
    return result


def inspect(path, entry, policy):
    r = json.loads(path.with_suffix(".json").read_text())
    assert r["sample"] == entry["sample"] and r["score"] == entry["score"]
    with np.load(path.with_suffix(".npz")) as src:
        q, ms, rgb = src["qpos"], src["camera_ms"].tolist(), src["rgb"]
        n = round(0.001 / float(src["dt"]))
    assert (
        sha(q) == entry["score"]["state_sha256"]
        and sha(rgb) == entry["score"]["camera_sha256"]
    )
    history = r["policy"]["return"][-2:]
    assert len(history) == 2 and all(
        f["used_ms"] == r["times_ms"]["end"] for f in history
    )
    assert [f["ms"] for f in history] == ms[-2:]
    packets = [
        Frame(t, q[t * n, :73].copy(), rgb[j])
        for j, t in zip((-2, -1), ms[-2:], strict=True)
    ]
    rows, valid = observations(packets)
    widths = [f["gap_mm"] for f in history]
    stage = history[0]["stage"]
    width_ok = (
        min(widths) > 35 if stage in ("ret_align", "ret_aim") else finger_ok(widths)
    )
    tick = history[-1]["used_ms"]
    reply = Reply(tick, tuple(packets), q[(tick - 2) * n, :73].copy())
    trials = negatives(policy, reply, stage)
    residual = []
    if valid:
        residual = np.mean(
            [f["fit"]["slot_error_mm"]["right"] for f in rows], axis=0
        ).tolist()
    # Score only after the estimate and comparator have finished.
    normal = target()[1]
    for row in rows:
        pose = q[row["ms"] * n, 73:]
        axis = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()[:, 2]
        row["true_slot_tilt_deg"] = angle(normal, axis)
        if "center_world_mm" in row["fit"]:
            row["center_error_mm"] = float(
                np.linalg.norm(pose[:3] * 1e3 - row["fit"]["center_world_mm"])
            )
            row["normal_error_deg"] = angle(axis, np.array(row["fit"]["normal_world"]))
    return {
        "id": entry["id"],
        "stopped": entry["outcome"],
        "camera_sha256": entry["score"]["camera_sha256"],
        "state_sha256": entry["score"]["state_sha256"],
        "handoff_tilt_deg": entry["score"]["handoff"]["normal_deg"],
        "optical": valid,
        "sensor_trials": trials,
        "gap_ok": width_ok,
        "gaps_mm": widths,
        "residual_mm": residual,
        "views": rows,
    }


def check(rows, cycles):
    source = {r["id"]: r for r in cycles if selected(r)}
    assert len(rows) == len(source)
    for row in rows:
        old = source.pop(row["id"])
        assert row["stopped"] == old["outcome"]
        for key in ("camera_sha256", "state_sha256"):
            assert row[key] == old["score"][key]
        assert row["handoff_tilt_deg"] == old["score"]["handoff"]["normal_deg"]
        assert len(row["views"]) == 2
        assert row["optical"] == clear(row["views"])
        trials = row["sensor_trials"]
        assert (trials["clean"] == "accepted") == (row["optical"] and row["gap_ok"])
        key = row["stopped"].rsplit("_", 1)[0]
        for side in ("left", "right"):
            for fault in ("black", "frozen"):
                assert trials[side + "_" + fault] == key + "_rgb"
    print("single-wrist failures rejected", len(rows) * 4)
    first = [w for r in rows for w in r["views"]]
    print(
        "return probe",
        len(rows),
        "optical",
        sum(r["optical"] for r in rows),
        "also gap",
        sum(r["optical"] and r["gap_ok"] for r in rows),
    )
    print(
        "max error (mm,deg)",
        max(x["center_error_mm"] for x in first),
        max(x["normal_error_deg"] for x in first),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT / "cycles")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.report or args.source / "summary"
    cycles = [
        json.loads(line) for line in (root / "cycles.jsonl").read_text().splitlines()
    ]
    path = root / "fusion_probe.jsonl"
    if not args.check:
        policy = Return(correct=True)
        policy.log["fusion"] = True
        rows = [
            inspect(args.source / r["id"], r, policy) for r in cycles if selected(r)
        ]
        path.write_text(
            "".join(
                json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                for row in rows
            )
        )
    check([json.loads(line) for line in path.read_text().splitlines()], cycles)


if __name__ == "__main__":
    main()
