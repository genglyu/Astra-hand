"""Replay the two round trips to separate vertical support from pinch force."""

import argparse
import json

import numpy as np
from chop_chain import BRISK, PLACED, STEPS
from chop_loads import reconstruct
from chop_model import EDGE, LENGTH, OUT, RADIUS, model
from hand import axis
from scipy.spatial.transform import Rotation

OUTPUT = OUT / "release.json"
SAMPLES = OUT / "release.npz"


def measure(program):
    ref = json.loads((OUT / (program.name + ".json")).read_text())
    with np.load(OUT / (program.name + ".npz")) as z:
        m = model(True, False, table=z["table"], target=z["center"])
        dt = float(z["dt"])
        q = z["qpos"]
        u = z["ctrl"]
        table = z["table"][2]
        normal = z["contact_force"]
        start, end = z["center"], z["goal"]
    assert ref["passed"] and len(q) == len(u) + 1 and dt == 0.001 / STEPS
    rebuilt = reconstruct(m, q, u)
    v = rebuilt["wrench"][:, 2, :, 2]
    support = v[:, [0, 1, 7]]  # vertical forces on the block, lower / upper / table
    np.testing.assert_allclose(normal[:, :2], rebuilt["normal"][:, :2, 6], atol=1e-9)
    np.testing.assert_allclose(normal[:, 4], support[:, 2], atol=1e-9)
    np.testing.assert_allclose(support.sum(1), rebuilt["inertial"][:, 2, 2], atol=1e-4)
    residual = rebuilt["residual"]
    force_error = float(np.linalg.norm(residual[:, :, :3], axis=-1).max())
    torque_error = float(np.linalg.norm(residual[:, :, 3:], axis=-1).max())
    assert force_error < 1e-4 and torque_error < 1e-5
    weight = float(-m.body("bite").mass[0] * m.opt.gravity[2])
    rods = q[:, 58:72].reshape(-1, 2, 7)
    tip_z = rods[:, :, 2] + axis(rods[:, :, 3:])[:, :, 2] * (LENGTH / 2 - RADIUS)
    clear_tips = (tip_z - table - RADIUS) * 1000.0
    Q = Rotation.from_quat(q[:, -4:], scalar_first=True).as_matrix()
    clearance = (q[:, -5] - 0.5 * EDGE * np.abs(Q[:, 2, :]).sum(1) - table) * 1000.0
    legs = []
    for i, r in enumerate(ref["legs"]):
        a = r["photo_ms"] * STEPS
        b = a + program.duration * STEPS
        goal = (start if i % 2 else end)[:2]
        error = (q[b, -7:-5] - goal) * 1000.0
        clear = np.flatnonzero(clearance[a:b] > 1)
        touch = np.flatnonzero((normal[a:b, :2] > 0.001).all(1))
        grasp = (normal[a:b, :2] > 0.001).all(1)
        hit = clear[0] + np.flatnonzero(support[a + clear[0] : b, 2] > 0.001)[0]
        loss = clear[0] + np.flatnonzero(~grasp[clear[0] :])[0]
        assert loss >= hit and hit / STEPS == r["destination_table_ms"]
        assert touch[-1] / STEPS == r["last_grip_ms"]
        np.testing.assert_allclose(np.linalg.norm(error), r["goal_error_mm"], atol=1e-8)
        load = support[a + hit : b, 2]
        avg = np.convolve(load, np.full(10 * STEPS, 1 / (10 * STEPS)), mode="valid")
        # Impact and unloading are distinct. Compare pre-contact braking to
        # the following 100 ms and finally to the unloaded final 300 ms.
        t = a + hit
        late = support[b - 300 * STEPS : b].mean(0)
        np.testing.assert_allclose(late, [0.0, 0.0, weight], atol=1e-5)
        legs.append(
            {
                "photo_ms": r["photo_ms"],
                "goal_error_mm": float(np.linalg.norm(error)),
                "xy_error_mm": error.tolist(),
                "max_clearance_mm": float(clearance[a:b].max()),
                "min_tip_clearance_mm": float(clear_tips[a:b].min()),
                "first_table_ms": float(hit / STEPS),
                "first_grip_interruption_ms": float(loss / STEPS),
                "last_bilateral_ms": float(touch[-1] / STEPS),
                "interrupted_before_last_ms": float(
                    (~grasp[hit : touch[-1] + 1]).sum() / STEPS
                ),
                "peak_table_force_n": float(load.max()),
                "peak_10ms_mean_table_force_n": float(avg.max()),
                "mean_support_n_100ms_before_touch": support[t - 100 * STEPS : t]
                .mean(0)
                .tolist(),
                "mean_support_n_100ms_after_touch": support[t : t + 100 * STEPS]
                .mean(0)
                .tolist(),
                "final_300ms_mean_support_n": late.tolist(),
                "peak_normal_on_cube_n": float(normal[a:b, :2].max()),
            }
        )
        print(
            program.name,
            i + 1,
            "placement mm",
            error.round(3),
            "table peak N",
            round(load.max(), 3),
            "support after touch mN",
            (1000 * support[t : t + 100 * STEPS].mean(0)).round(1),
            flush=True,
        )
    return {
        "held_to_table": True,
        "control_sha256": ref["control_sha256"],
        "weight_n": weight,
        "max_force_residual_n": force_error,
        "max_moment_residual_nm": torque_error,
        "legs": legs,
    }, support.copy()


def audit(check=False):
    data = {
        "force_columns": ["lower_z_n", "upper_z_n", "table_z_n"],
        "dt": 0.001 / STEPS,
    }
    forces = {}
    for action in (BRISK, PLACED):
        data[action.name], forces[action.name] = measure(action)
    if check:
        assert json.loads(OUTPUT.read_text()) == data
        with np.load(SAMPLES) as z:
            assert set(z) == set(forces)
            for k, v in forces.items():
                np.testing.assert_array_equal(v, z[k])
    else:
        OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(SAMPLES, **forces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    audit(parser.parse_args().check)
