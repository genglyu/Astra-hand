"""Isolate the transfer preload in a low-friction, matched pair of picks."""

import argparse
import json

import numpy as np
from chop_camera import free_pose
from chop_design import TAIL_GRIP
from chop_loads import reconstruct
from chop_model import OUT
from chop_record import OFFSET, meta, photograph
from chop_trial import TAIL, Station, motion
from PIL import Image
from t800_record import prove
from t800_trial import initial

MODES = ("slip", "steady")
MU = 0.35


def stamps():
    return np.union1d(np.arange(0, 4420, 40), np.arange(1840, 2240, 10))


def diagnose(s, d, r):
    # All metrics here come from an independent open-loop replay.
    z = reconstruct(s.m, d["qpos"], d["ctrl"])
    np.testing.assert_allclose(
        z["normal"][:, :2, 6], d["contact_force"][:, :2], atol=1e-9
    )
    rows = z["contact_rows"]
    selected = rows[(rows[:, 1] < 2) & (rows[:, 2] == 6) & (rows[:, 7] > 0.001)]
    tangential = np.sqrt(
        np.maximum(np.sum(selected[:, 8:11] ** 2, axis=1) - selected[:, 7] ** 2, 0)
    )
    indices = tuple(selected[:, :2].astype(int).T)
    utilization = np.zeros((len(d["ctrl"]), 2))
    np.maximum.at(utilization, indices, tangential / (MU * selected[:, 7]))
    grip = d["contact_force"][:, :2]
    clear = np.flatnonzero(d["clearance_mm"][:-1] > 1)
    first = int(clear[0])
    loss = int(np.flatnonzero((grip[first:] <= 0.001).any(1))[0] + first)
    hit = int(np.flatnonzero(d["contact_force"][first:, 4] > 0.001)[0] + first)
    # The generic test only expects a destination landing after 2.6 s.
    # An early fall is not a successful landing even after it has settled.
    if hit < 5200:
        r["destination_table_ms"] = None
    table = s.m.geom("table").id
    bite = s.m.geom("morsel").id
    assert s.m.geom_priority[bite] > s.m.geom_priority[table]
    probe = slice(3830, 3890)
    r.update(
        first_grip_interruption_ms=loss * 0.5,
        contact_with_table_after_lift_ms=hit * 0.5,
        ideal_symmetric_per_side_n=r["cube_mass_g"]
        * 0.001
        * abs(r["gravity"][2])
        / (2 * MU),
        overlap_before_landing_mm=(1000 * d["penetration_m"][:hit].max(0)).tolist(),
        impact_peak_overlap_mm=float(1000 * d["contact_depth"][hit:, 4].max()),
        peak_residual_n=float(np.linalg.norm(z["residual"][:, :, :3], axis=-1).max()),
        peak_residual_nm=float(np.linalg.norm(z["residual"][:, :, 3:], axis=-1).max()),
        mean_normal_n_1915_to_1945=grip[probe].mean(0).tolist(),
        median_peak_shear_ratio_1915_to_1945=np.median(
            utilization[probe], axis=0
        ).tolist(),
        vertical_by_stick_n_1915_to_1945=z["wrench"][probe, 2, :2, 2].mean(0).tolist(),
    )
    return {"max_shear_ratio": utilization, "vertical_n": z["wrench"][:, 2, :2, 2]}


def record(check=False):
    s = Station(visual=True, **TAIL)
    s.m.geom("morsel").friction[0] = MU
    state = initial(s.m, s.opening(OFFSET), s.plan)
    eye = state.body("LINK_O2S_LEFT_RGB")
    rgb = np.asarray(Image.open(photograph("tail")))
    fit = free_pose(rgb, eye.xmat.reshape(3, 3), eye.xpos, s.prior, s.Z)
    assert fit is not None
    shift = (fit["center"] - s.prior)[:2]
    with np.load(OUT / "tail.npz") as origin:
        np.testing.assert_array_equal(shift, origin["shift"])
        np.testing.assert_array_equal(origin["qpos"][0], state.qpos)
    base = None
    for key in MODES:
        trim = TAIL["trim"] if key == "steady" else None
        s.fingers = motion(s.ctrl, TAIL["profile"], True, trim)
        d = s.run(OFFSET, shift, fit["yaw_deg"])
        r = meta(s.m, d, TAIL_GRIP)
        assert r["passed"] == (key == "steady") and r["clearance_mm"] > 65
        assert (
            not r["unexpected_contacts"]
            and not r["limit_errors"]
            and not r["torque_clipping"]
        )
        assert not r["sticks_on_table_n"] and not r["direct_hand_on_cube_n"]
        r.update(
            mode=key,
            mu=MU,
            trim_rad=list(trim or (0.0, 0.0, 0.0)),
            yaw_command_deg=fit["yaw_deg"],
        )
        if base is not None:
            np.testing.assert_array_equal(d["plan"], base["plan"])
            diff = d["ctrl"][:, :22] != base["ctrl"][:, :22]
            np.testing.assert_array_equal(np.flatnonzero(diff.any(0)), [0, 3, 11])
            first = np.flatnonzero(diff.any(1))[0]
            np.testing.assert_array_equal(
                d["qpos"][: first + 1], base["qpos"][: first + 1]
            )
        else:
            base = d
        prove(s.m, d["qpos"], d["ctrl"])
        data = {
            k: d[k]
            for k in (
                "qpos",
                "ctrl",
                "contact_force",
                "clearance_mm",
                "tips",
                "center",
                "goal",
                "table",
                "dt",
            )
        }
        data.update(diagnose(s, d, r))
        assert max(r["overlap_before_landing_mm"]) < 0.4
        assert (
            r["first_grip_interruption_ms"] < r["contact_with_table_after_lift_ms"]
        ) == (key == "slip")
        assert r["peak_residual_n"] < 0.0001 and r["peak_residual_nm"] < 0.00001
        report = OUT / (key + ".json")
        trial = OUT / (key + ".npz")
        if check:
            assert r == json.loads(report.read_text())
            with np.load(trial) as ref:
                for k, v in data.items():
                    np.testing.assert_array_equal(ref[k], v)
        else:
            report.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
            np.savez_compressed(trial, **data)
        print(
            key,
            "contact first interrupted at",
            r["first_grip_interruption_ms"],
            "ms, table contact at",
            r["contact_with_table_after_lift_ms"],
            "ms",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    record(p.parse_args().check)
