"""Test small closing pulses, with or without a cue from the previous transfer.

The first three transfers, the next exposure and the entire physical state
before the final pick are shared. Only the last hand targets can differ.
"""

import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import chop_repeat as repeat
import numpy as np
from chop_camera import SIZE
from chop_chain import PLACED, STEPS
from chop_design import TAIL_GRIP
from chop_model import CACHE, OUT
from chop_plan import smooth
from chop_trial import TAIL, Station, advance, reference
from chop_yaw import crop_bounds
from t800_trial import HAND

EARLY = 0.020
LATE = 0.060
WINDOW = np.arange(3730, 3752, 2)
RING_THRESHOLD_MRAD = 88.4
YAW_THRESHOLD = -7.9
ACTIONS = ("original", "early", "late", "both")
QUANTA = (0.0, 0.25, 1.0, 2.0, 5.0)


def pulses(ctrl, u, action):
    """Use the existing opening-to-closing joint displacement as a direction."""
    if action == "original":
        return u
    assert action in ACTIONS
    t = np.arange(0, PLACED.duration, 2)
    w = np.zeros_like(t, dtype=float)
    if action in ("early", "both"):
        w += EARLY * smooth((t - 760) / 265) * (1.0 - smooth((t - 1300) / 270))
    if action in ("late", "both"):
        w += LATE * smooth((t - 2230) / 420) * (1.0 - smooth((t - 3080) / 185))
    delta = (w[:, None] * ctrl["du"]).repeat(2 * STEPS, axis=0)
    return np.clip(u + delta, ctrl["lo"], ctrl["hi"])


def decisions(angles, yaw_deg):
    """The two alternative policies each read just one of these two inputs."""

    def choose(flag):
        return "both" if flag else "original"

    options = {k: k for k in ACTIONS}
    options["yaw"] = choose(yaw_deg > YAW_THRESHOLD)
    signal = np.asarray(angles) * 1000
    for unit in QUANTA:
        q = np.rint(signal / unit) * unit if unit else signal
        options[f"ring_{unit:g}"] = choose(q.mean() < RING_THRESHOLD_MRAD)
    for bias in (-1, 1):
        q = np.rint(signal + bias)
        options[f"ring_1_bias_{bias}"] = choose(q.mean() < RING_THRESHOLD_MRAD)
    return options


def effort(leg):
    move = np.diff(leg["qpos"][:, HAND], axis=0)
    work = leg["torque_nm"][:, HAND] * move
    n = leg["contact_force"][:, :2]
    return {
        "positive_work_j": float(np.maximum(work, 0.0).sum()),
        "joint_travel_rad": float(np.abs(move).sum()),
        "mean_weaker_normal_n": [
            float(n[a * STEPS : b * STEPS].min(1).mean())
            for a, b in ((970, 1100), (1300, 1750), (2600, 2800))
        ],
    }


def run_case(case):
    trial = {}

    def observe(s, j, state, leg, metrics):
        if j == 2:
            assert s.m.joint(HAND[14]).name == "right_ring_MCP_AA"
            trial["ring_rad"] = leg["qpos"][WINDOW * STEPS, HAND[14]].tolist()
        if j != 3:
            return
        # The original 3 transfers continue to exist even if this pick fails.
        # This function cannot alter them or the original fourth trajectory.
        np.testing.assert_array_equal(state.qpos, leg["qpos"][0])
        trial["actions"] = {"original": dict(metrics, **effort(leg))}
        u = leg["ctrl"][:, :22]
        for name in ACTIONS[1:]:
            alt = pulses(s.ctrl, u, name)
            first = np.flatnonzero((alt != u).any(1))[0]
            v = advance(s.m, leg["plan"], alt, state=copy.copy(state))
            for key in ("center", "goal", "table", "offset", "shift"):
                v[key] = leg[key]
            np.testing.assert_array_equal(
                v["qpos"][: first + 1], leg["qpos"][: first + 1]
            )
            res = repeat.measure(s.m, v, j, True)
            res.update(effort(v))
            trial["actions"][name] = res

    trajectory, images = repeat.run(case, "placed", placement=True, observer=observe)
    trial["reference"] = trajectory
    if "actions" in trial:
        fit = trajectory["observations"][-1]["fit"]
        trial["decisions"] = decisions(trial["ring_rad"], fit["yaw_deg"])
    return trial, images


def results(rows):
    usable = [r for r in rows if "actions" in r]
    stats = {}
    for mode in decisions(np.zeros(len(WINDOW)), 0.0):
        chosen = [r["decisions"][mode] for r in usable]
        selected = [r["actions"][a] for r, a in zip(usable, chosen, strict=True)]
        success = [v for v in selected if v["pass_with_pose"]]
        stats[mode] = {
            "complete": len(success),
            "changed": sum(a != "original" for a in chosen),
            "fourth_error_mm_median": float(
                np.median([x["goal_error_mm"] for x in success])
            )
            if success
            else None,
            "fourth_mean_positive_work_j": float(
                np.mean([x["positive_work_j"] for x in selected])
            )
            if selected
            else None,
            "fourth_mean_joint_travel_rad": float(
                np.mean([x["joint_travel_rad"] for x in selected])
            )
            if selected
            else None,
            "fourth_largest_contact_n": max(
                (v["peak_on_cube_n"] for v in selected), default=None
            ),
        }
    return stats


def exercise(n, seed, jobs, folder):
    plans = reference(TAIL_GRIP), reference(TAIL_GRIP, reverse=True)
    scene = Station(plans[0], **TAIL)
    cases = list(repeat.scenarios(n, seed, True))
    rows, images = [], []
    with ProcessPoolExecutor(jobs, initializer=repeat.setup, initargs=(plans,)) as pool:
        for row, frames in pool.map(run_case, cases, chunksize=1):
            rows.append(row)
            images.extend(frames)
            print(
                len(rows),
                {
                    k: s["complete"]
                    for k, s in results(rows).items()
                    if k in (*ACTIONS, "yaw", "ring_1")
                },
                flush=True,
            )
    doc = {
        "n": n,
        "seed": seed,
        "scenarios": cases,
        "results": rows,
        "stats": results(rows),
        "ring_ms": WINDOW.tolist(),
        "ring_threshold_mrad": RING_THRESHOLD_MRAD,
        "yaw_threshold_deg": YAW_THRESHOLD,
        "early_fraction": EARLY,
        "late_fraction": LATE,
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "cues_images.npz",
        rgb=np.stack(images),
        prior=scene.prior,
        goal=scene.goal,
        Z=scene.Z,
    )
    (folder / "cues.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    check(folder)


def check(folder=OUT):
    doc = json.loads((folder / "cues.json").read_text())
    assert doc["scenarios"] == list(repeat.scenarios(doc["n"], doc["seed"], True))
    assert doc["stats"] == results(doc["results"])
    assert (
        doc["ring_ms"] == WINDOW.tolist()
        and doc["ring_threshold_mrad"] == RING_THRESHOLD_MRAD
    )
    assert doc["yaw_threshold_deg"] == YAW_THRESHOLD
    assert doc["early_fraction"] == EARLY and doc["late_fraction"] == LATE
    with np.load(folder / "cues_images.npz") as z:
        photos = z["rgb"]
        centers = z["prior"], z["goal"]
        Q = z["Z"]
    rgb = np.zeros((*SIZE[::-1], 3), np.uint8)
    with np.load(OUT / "placed.npz") as z, np.load(TAIL_GRIP) as ctrl:
        u = z["ctrl"][-STEPS * PLACED.duration :, :22]
        hashes = {
            k: hashlib.sha256(pulses(ctrl, u, k).tobytes()).hexdigest() for k in ACTIONS
        }
    assert len(set(hashes.values())) == len(ACTIONS)
    cursor = 0
    for case, row in zip(doc["scenarios"], doc["results"], strict=True):
        ref = row["reference"]
        assert ref["index"] == case["index"]
        for j, obs in enumerate(ref["observations"]):
            prior = centers[j % 2]
            R, org = np.asarray(obs["R"]), np.asarray(obs["org"])
            rgb.fill(0)
            rgb[crop_bounds(prior, R, org)] = photos[cursor]
            cursor += 1
            fit = repeat.solve(rgb, R, org, prior, Q)
            assert fit == obs["fit"]
        if len(ref["legs"]) < 4:
            assert "actions" not in row and ref["complete"] < 4
            continue
        assert len(row["ring_rad"]) == len(WINDOW)
        assert row["decisions"] == decisions(
            row["ring_rad"], ref["observations"][-1]["fit"]["yaw_deg"]
        )
        assert list(row["actions"]) == list(ACTIONS)
        assert all(
            row["actions"]["original"][k] == v for k, v in ref["legs"][-1].items()
        )
        for name, outcome in row["actions"].items():
            assert hashes[name] == outcome["hand_sha256"]
            assert outcome["pass_with_pose"] == (
                outcome["passed"]
                and outcome["max_rotation_deg"] <= 20
                and outcome["held_to_table"]
            )
            if outcome["pass_with_pose"]:
                assert outcome["human_grip_criteria"] and outcome["physical_limits_ok"]
                assert outcome["first_table_ms"] <= outcome["first_loss_ms"]
                assert (
                    outcome["continuous_grip_above_1mm"]
                    and outcome["above_1mm_ms"] >= 1500
                )
                assert outcome["goal_error_mm"] < 6 and outcome["clearance_mm"] >= 65
    assert cursor == len(photos)
    print(
        "Checked",
        cursor,
        "images, ring angle decisions, finger commands and outcomes.",
        {k: s["complete"] for k, s in doc["stats"].items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--seed", type=int, default=961533)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    target = CACHE if a.scratch else OUT
    if a.check:
        check(target)
    elif min(a.n, a.jobs) < 1:
        p.error("Provide positive job and trial counts.")
    else:
        exercise(a.n, a.seed, a.jobs, target)
