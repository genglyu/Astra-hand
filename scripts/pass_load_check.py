"""Offline causal check of encoder sensitivity, separate from scored trials.

Replay from the desk to the beginning of the 80 ms probe, then fork the
integrator into two models with identical state, motors and noise. Only the
hidden center of mass changes in the second branch. No action is chosen from
either diagnostic rollout. The archived episodes remain unmodified.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from hand_audit import initialize
from hand_stats import read, records
from pass_load import linear
from pass_load_fit import MODEL, metrics, sha
from pass_policy import MEASURE, PROBE
from pen_protocol import checksum
from pick_world import MOTORS, NQ, OUT, build


def step(m, d, ctrl):
    d.ctrl[:] = ctrl
    mj.mj_step(m, d, nstep=2)


def fork(m, d, m2, d2):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    assert mj.mj_stateSize(m, spec) == mj.mj_stateSize(m2, spec)
    state = np.empty(mj.mj_stateSize(m, spec))
    mj.mj_getState(m, d, state, spec)
    mj.mj_setState(m2, d2, state, spec)
    np.testing.assert_array_equal(d2.qpos, d.qpos)
    np.testing.assert_array_equal(d2.qvel, d.qvel)
    np.testing.assert_array_equal(d2.qacc_warmstart, d.qacc_warmstart)


def check(folder, seen, model, release):
    config = read(folder / "protocol.json")
    rows = records(folder)
    audit = read(folder / "audit.json")
    assert audit["protocol_sha256"] == checksum(folder / "protocol.json")
    m = build(visual=True, moving=config["moving"])
    m2 = build(visual=True, moving=config["moving"])
    assert m.opt.timestep == m2.opt.timestep == 0.0005
    d, d2 = mj.MjData(m), mj.MjData(m2)
    base = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
    result = []
    skips = {"no_probe": 0, "duplicate_start": 0}
    for entry in audit["cases"]:
        path = folder / entry["archive"]
        assert checksum(path) == entry["sha256"]
        r = rows[entry["id"]]
        c = r["case"]
        assert c == config["cases"][r["id"]]
        event = next((e for e in r["events"] if e["state"] == "spin"), None)
        if event is None or event["probe_ms"] != PROBE:
            skips["no_probe"] += 1
            continue
        t = event["t"]
        h = MOTORS[event["side"]]
        handover = next(
            e
            for e in reversed(r["events"])
            if e["state"] == "transfer" and e.get("approved") and e["t"] < t
        )
        assert handover["let_go"] + 175 == t
        origin = handover["let_go"] if release else t
        with np.load(path, allow_pickle=False) as source:
            q = source["q"]
            u = source["u"][: t + PROBE]
            assert 0 < t and t + PROBE < len(q)
            start = hashlib.sha256(q[origin].tobytes()).hexdigest()
            if start in seen:
                skips["duplicate_start"] += 1
                continue
            seen.add(start)
            original = source["encoders"][t + MEASURE][:, h]
            noise = original - q[t + MEASURE][:, h]
            v0 = source["v"][origin - 1]
        other = config["cases"][r["id"] ^ 1]
        assert (
            c
            | {
                "sign": -c["sign"],
                "z": [c["z"][0], -c["z"][1], c["z"][2]],
            }
            == other
        )
        initialize(m, d, c, base)
        initialize(m2, d2, other, base)
        for packet in u[:origin]:
            step(m, d, packet)
        np.testing.assert_allclose(d.qpos, q[origin], rtol=0, atol=1e-9)
        np.testing.assert_allclose(d.qvel, v0, rtol=0, atol=1e-9)
        fork(m, d, m2, d2)
        for packet in u[origin:t]:
            step(m, d, packet)
            step(m2, d2, packet)
        a = [d.qpos.copy()]
        b = [d2.qpos.copy()]
        for packet in u[t:]:
            step(m, d, packet)
            step(m2, d2, packet)
            a.append(d.qpos.copy())
            b.append(d2.qpos.copy())
        assert not any(w.number for w in [*d.warning, *d2.warning])
        a, b = np.stack(a), np.stack(b)
        ref_error = float(np.max(np.abs(a - q[t : t + PROBE + 1])))
        assert ref_error <= 1e-9
        joint = np.stack([a[MEASURE][:, h] + noise, b[MEASURE][:, h] + noise])
        np.testing.assert_allclose(joint[0], original, atol=1e-9, rtol=0)
        if not release:
            np.testing.assert_array_equal(joint[0, 0], joint[1, 0])
        estimate = linear(model, joint) * event["direction"]
        if c["sign"] > 0:
            estimate = estimate[::-1]
        item = {
            "archive": path.name,
            "id": r["id"],
            "pose_sha256": start,
            "archive_sha256": entry["sha256"],
            "reference_position_max_abs": ref_error,
            "initial_probe_displacement_mm": float(
                np.linalg.norm((a[0] - b[0])[NQ : NQ + 3]) * 1000
            ),
            "final_displacement_mm": float(
                np.linalg.norm((a[-1] - b[-1])[NQ : NQ + 3]) * 1000
            ),
            "axis_offset_mm": abs(c["z"][1]),
            "estimated_minus_mm": float(estimate[0]),
            "estimated_plus_mm": float(estimate[1]),
        }
        print(folder.name, path.name, ref_error, np.round(estimate, 3), flush=True)
        result.append(item)
    return {"seed": config["seed"], "n": len(result), "skipped": skips, "rows": result}


def summarize(rows):
    if not rows:
        return {}
    y = np.array([[r["estimated_minus_mm"], r["estimated_plus_mm"]] for r in rows])
    t = np.array([r["axis_offset_mm"] for r in rows])
    diff = y[:, 1] - y[:, 0]
    return {
        "minus": metrics(-t, y[:, 0]),
        "plus": metrics(t, y[:, 1]),
        "both_correct": int(((y[:, 0] < 0) & (y[:, 1] > 0)).sum()),
        "paired_difference": metrics(2.0 * t, diff),
        "difference_median_mm": float(np.median(diff)),
        "center_bias_median_abs_mm": float(np.median(np.abs(y.mean(axis=1)))),
    }


def main(root, runs, out, release=False):
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    model = dict(np.load(MODEL, allow_pickle=False))
    seen = set()
    groups = {name: check(root / name, seen, model, release) for name in runs}
    for name, group in groups.items():
        group.update(summarize(group["rows"]))
        print(name, {k: v for k, v in group.items() if k != "rows"})
    result = {
        "model_sha256": sha(MODEL),
        "probe_ms": PROBE,
        "reversal_ms_before_probe": 175 if release else 0,
        "distinct_poses": len(seen),
        "groups": groups,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "groups"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--runs", nargs="+", default=["desk", "probe/default"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--at-release",
        action="store_true",
        help="Reverse 175 ms earlier, when the donor starts to open",
    )
    args = ap.parse_args()
    main(args.root, args.runs, args.out, args.at_release)
