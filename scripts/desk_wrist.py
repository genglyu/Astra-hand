"""Post-run wrist geometry from audited full-body trajectories only.

Every available raw control episode is inspected, including losses before
takeoff and interrupted rotations. Keep a single reference across the 80 ms
probe, all consecutive retries, and the final brake of each continuous hold.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import axis
from hand_stats import records
from pass_path import PALMS
from pen_policy import END, PERIOD, SETTLE
from pen_protocol import checksum, dump
from pick_world import ARMS, NQ, OUT, build
from spin import FWD

NAMES = ("right", "left")


@lru_cache(maxsize=2)
def world(moving):
    model = build(visual=True, moving=moving)
    for side, name in enumerate(NAMES):
        body = model.body(PALMS[name]).id
        assert model.body_jntnum[body] == 0
        assert model.body(model.body_parentid[body]).name.startswith("LINK_WRIST_ROLL")
        j = []
        while body > 0:
            start = model.body_jntadr[body]
            end = start + model.body_jntnum[body]
            j.extend(model.jnt_qposadr[start:end])
            body = model.body_parentid[body]
        np.testing.assert_array_equal(j[::-1], np.r_[12, ARMS[side]])
    return model, mj.MjData(model)


def kinematics(q, side):
    m, data = world(q.shape[1] == NQ + 9)
    assert q.shape[1] == m.nq
    palm = data.body(PALMS[NAMES[side]])
    wrist = data.body(m.body_parentid[palm.id])
    w, p = np.empty((2, len(q), 3))
    R = np.empty((len(q), 3, 3))
    for i, sample in enumerate(q):
        data.qpos[:] = sample
        mj.mj_kinematics(m, data)
        w[i] = wrist.xpos
        p[i] = palm.xpos
        R[i] = palm.xmat.reshape(3, 3)
    return w, p, R


def displacement(x):
    return float(np.linalg.norm(x - x[0], axis=1).max() * 1000)


def rotation_mrad(R):
    cosine = (np.einsum("tij,ij->t", R, R[0]) - 1.0) * 0.5
    return float(1000 * np.arccos(np.clip(cosine.min(), -1, 1)))


def geometry(n, center):
    radius = np.hypot(n @ FWD, n[:, 1])
    turns = np.unwrap(np.arctan2(-n[:, 1], n @ FWD)) / (2 * np.pi)
    turns -= turns[0]
    ends = SETTLE + np.arange(6) * PERIOD
    cycles = radius[SETTLE : ends[-1] + 1]
    means = [cycles[k * PERIOD : (k + 1) * PERIOD + 1].mean() for k in range(5)]
    passed = (
        radius.min() > 0.08
        and min(means) > 0.29
        and abs(np.diff(turns[ends]) - 1.0).max() < 0.125
        and abs(turns[ends[1:]] - np.arange(1, 6)).max() < 0.125
        and abs(turns[-1] - 5.0) < 0.06
        and np.linalg.norm(np.ptp(center[-501:], axis=0)) < 2.0
        and np.ptp(turns[-501:]) * 360.0 < 7.0
    )
    return bool(passed), turns


def compare(q, p, R, event, metrics, offset):
    side, direction = event["side"], event["direction"]
    verify = q[:, np.r_[12, ARMS[side]]]
    drift = np.max(np.abs(verify - verify[0])) * 1000
    assert abs(drift - metrics["wrist_mrad"]) <= 1e-10
    physical = not any(
        reason in ("unsteady_wrist", "other_hand", "brake_support")
        or reason.startswith("contact_")
        for reason in metrics["reasons"]
    )
    mirror = np.array([1.0, 1.0 - 2 * side, 1.0])
    u = axis(q[:, NQ + 3 : NQ + 7])
    center = q[:, NQ : NQ + 3] * 1000 + offset * u
    start_ok, fixed = geometry(
        direction * (u @ R[0]) * mirror, ((center - 1000 * p[0]) @ R[0]) * mirror
    )
    moving_ok, relative = geometry(
        direction * np.einsum("ti,tij->tj", u, R) * mirror,
        np.einsum("ti,tij->tj", center - 1000 * p, R) * mirror,
    )
    assert abs(metrics["net"] - fixed[-1]) < 1e-9
    assert (start_ok and physical) == metrics["success"]
    error = float(np.max(np.abs(fixed - relative)))
    return moving_ok and physical, error


def windows(row):
    events = [e for e in row["events"] if e["state"] == "spin"]
    blocks = []
    for event, metric in zip(events, row["spin"], strict=True):
        if event["probe_ms"] == 80:
            blocks.append([])
        else:
            assert event["probe_ms"] == 0 and blocks
            previous = blocks[-1][-1][0]
            assert event["side"] == previous["side"]
            assert event["t"] == previous["t"] + previous["probe_ms"] + END
        blocks[-1].append((event, metric))
    return blocks


def hold(block, offset, q, request):
    first, last = block[0][0], block[-1][0]
    start = first["t"]
    end = min(len(q) - 1, last["t"] + last["probe_ms"] + END)
    side = first["side"]
    joints = np.r_[12, ARMS[side]]
    sample = q[start : end + 1]
    w, p, R = kinematics(sample, side)
    u = request[start:end, joints]
    actual = sample[:, joints]
    passes, relative, incomplete = [], [], []
    for event, metric in block:
        a = event["t"] + event["probe_ms"] - start
        section = slice(a, a + END + 1)
        if "net" not in metric:
            incomplete.append(event["t"])
            continue
        ok, error = compare(
            sample[section], p[section], R[section], event, metric, offset
        )
        relative.append(ok)
        passes.append((metric["success"], error))
    return {
        "start_ms": start,
        "end_ms": end,
        "side": NAMES[side],
        "attempts": len(block),
        "interrupted_ms": incomplete,
        "local_pass": sum(p for p, _ in passes),
        "lost_in_moving_frame": sum(
            p and not r for (p, _), r in zip(passes, relative, strict=True)
        ),
        "gained_in_moving_frame": sum(
            not p and r for (p, _), r in zip(passes, relative, strict=True)
        ),
        "max_pass_turn_delta": max((v for p, v in passes if p), default=None),
        "target_mrad": float(1000 * np.abs(u - u[0]).max()) if len(u) else None,
        "joint_mrad": float(1000 * np.abs(actual - actual[0]).max()),
        "wrist_mm": displacement(w),
        "palm_mm": displacement(p),
        "rotation_mrad": rotation_mrad(R),
    }


def brief(rows):
    holds = [h for row in rows for h in row["holds"]]
    t = {
        "archives": len(rows),
        "no_hold": sum(not row["holds"] for row in rows),
        "holds": len(holds),
        "interrupted": sum(len(h["interrupted_ms"]) for h in holds),
    }
    for field in (
        "attempts",
        "local_pass",
        "lost_in_moving_frame",
        "gained_in_moving_frame",
    ):
        t[field] = sum(s[field] for s in holds)
    for field in (
        "target_mrad",
        "joint_mrad",
        "wrist_mm",
        "palm_mm",
        "rotation_mrad",
        "max_pass_turn_delta",
    ):
        t[field] = max((s[field] for s in holds if s[field] is not None), default=None)
    return t


def check(root, summary):
    output = {"summary_sha256": checksum(summary), "runs": {}}
    meta = json.loads(summary.read_text())
    for key in meta["groups"]:
        folder = root / key
        source = meta["sources"][key]
        assert source["protocol_sha256"] == checksum(folder / "protocol.json")
        assert source["results_sha256"] == checksum(folder / "results.jsonl")
        rows = records(folder)
        found = []
        for row in rows:
            c = row["case"]
            name = f"{c['group']}_{c['pair']}_{c['sign']:+d}.npz"
            if name not in source["motor_replays"]:
                continue
            file = folder / name
            assert source["motor_replays"][name] == checksum(file)
            blocks = windows(row)
            with np.load(file, allow_pickle=False) as z:
                q, request = z["q"], z["demand"]
            assert len(q) == row["elapsed_ms"] + 1 == len(request) + 1
            found.append(
                {
                    "archive": name,
                    "id": row["id"],
                    "holds": [hold(block, c["z"][1], q, request) for block in blocks],
                }
            )
        assert len(found) == len(source["motor_replays"])
        output["runs"][key] = found
        print(key, len(found), "recordings", flush=True)
    output["by_run"] = {key: brief(rows) for key, rows in output["runs"].items()}
    output["all_archives"] = brief(
        [r for rows in output["runs"].values() for r in rows]
    )
    print("Wrist geometry", output["all_archives"])
    return output


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Wrist audit requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    file = args.summary or args.root / "evidence/summary.json"
    dump(args.out or file.with_name("wrist.json"), check(args.root, file))
