"""Read realized palm rotation and braking onset from the selected independent run."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from skill_continue import references
from skill_cycles import title
from skill_entry import sha
from skill_gap import response
from skill_receive import RIGHT_CENTER, kinematic, pose
from skill_world import OUT
from wrist_profile import DISK, disk

CASE = "slippery_coin_08"


def wrist(encoders):
    """Use the calibrated pinch frame and robot angles only."""
    m = kinematic()
    d = mj.MjData(m)
    assert encoders.shape == (73,)
    d.qpos[:] = encoders
    mj.mj_kinematics(m, d)
    face, R = pose(d, "right")
    return face + R @ (DISK - RIGHT_CENTER), R


def readback(source, audit):
    r = audit["report"]
    t = r["times_ms"]
    with np.load(source.with_suffix(".npz")) as raw:
        q, u, f = raw["qpos"], raw["ctrl"], raw["force"]
        n = round(0.001 / float(raw["dt"]))
    assert sha(q) == audit["audit"]["reconstructed"]["qpos"]
    assert sha(f) == audit["audit"]["reconstructed"]["force"]
    assert sha(u) == r["score"]["control_sha256"]
    origin, axes = wrist(q[n * t["ret_aim"], :73])
    transverse = axes @ disk()[:, 1]
    readings = []
    for ms in (
        t["ret_aim"],
        t["ret_aim"] + 190,
        t["ret_aim"] + 380,
        t["ret_rim"],
        t["ready"],
    ):
        center, rotation = wrist(q[n * ms, :73])
        vec = np.rad2deg(Rotation.from_matrix(rotation @ axes.T).as_rotvec())
        readings.append(
            {
                "ms": ms,
                "displacement_mm": (axes.T @ (center - origin)).tolist(),
                "tilt_deg": float(vec @ transverse),
                "off_axis_deg": float(
                    np.linalg.norm(vec - (vec @ transverse) * transverse)
                ),
            }
        )
    # The moving receiver starts at t=1240 ms of the old references. Take
    # the entire 650 ms closure before any new settling or release block.
    _, ref = references()
    nominal = ref[1240 // 2 : 1890 // 2, 22:44]
    start = t["demo_rim"] * n
    end = start + 650 * n
    delta = nominal - u[start : end : 2 * n, 22:44]
    axis = response()
    reduction = (delta @ axis) / (axis @ axis)
    np.testing.assert_allclose(delta, np.outer(reduction, axis), atol=1e-14)
    first = int(np.flatnonzero(reduction > 1e-4)[0]) * 2
    left = f[start:end, 5:7]
    contact = float(np.flatnonzero(left.max(1) > 0.02)[0] / n)
    shared = float(np.flatnonzero(f[start:end, [1, 2, 5, 6]].min(1) > 0.03)[0] / n)
    return {
        "id": CASE,
        "state_sha256": sha(q),
        "control_sha256": sha(u),
        "force_sha256": sha(f),
        "encoders": readings,
        "brake_at_ms": first,
        "left_contact_ms": contact,
        "shared_ms": shared,
        "relief_n": reduction.round(7).tolist(),
    }


def check(data, audit):
    r = audit["report"]
    s, t, p = r["score"], r["times_ms"], r["policy"]
    assert data["id"] == CASE and s["passed"]
    assert (
        data["control_sha256"] == s["control_sha256"]
        and data["state_sha256"] == s["state_sha256"]
    )
    assert data["force_sha256"] == audit["audit"]["reconstructed"]["force"]
    start, middle, end, settled, ready = data["encoders"]
    assert [r["ms"] - t["ret_aim"] for r in (start, middle, end, settled)] == [
        0,
        190,
        380,
        520,
    ]
    assert start["ms"] == t["ret_aim"] and settled["ms"] == t["ret_rim"]
    assert ready["ms"] == t["ready"]
    assert abs(settled["tilt_deg"] - p["tilt"]["applied_deg"]) < 0.1
    assert abs(ready["tilt_deg"]) < 0.1
    relief = np.array(data["relief_n"])
    assert (
        len(relief) == 325
        and 0 <= relief.min() <= relief.max() <= p["left_brake"]["limit_n"]
    )
    assert data["brake_at_ms"] == 2 * np.flatnonzero(relief > 1e-4)[0]
    assert data["shared_ms"] + t["demo_rim"] == s["shared_window_ms"][0]
    assert data["brake_at_ms"] < data["left_contact_ms"] <= data["shared_ms"]
    print(
        "observed tilt",
        settled["tilt_deg"],
        "deg, lead",
        data["left_contact_ms"] - data["brake_at_ms"],
        "ms",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=OUT / title(False, True, False, "brake", True)
    )
    p.add_argument("--report", type=Path, default=Path("reports/skills"))
    p.add_argument("--out", type=Path, default=OUT / "film/follow_readback.json")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    audit = json.loads((args.report / f"follow_{CASE}.json").read_text())
    if args.check:
        check(json.loads((args.report / "follow_readback.json").read_text()), audit)
        return
    data = readback(args.source / CASE, audit)
    check(data, audit)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
