"""Compare per-cycle finger corrections to unchanged finger commands on new starts.

Each side follows its own live state, including new RGB exposures. The score is
the length of the uninterrupted successful prefix, truncated at four transfers.
"""

import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from chop_camera import SIZE, Camera, free_pose
from chop_chain import BRISK, PLACED, STEPS, check_bridge, command, connect, retime
from chop_design import TAIL_GRIP
from chop_model import CACHE, OUT, RADIUS
from chop_record import OFFSET
from chop_trial import TAIL, Station, advance, evaluate, reference
from chop_yaw import crop_bounds
from t800_trial import HAND, initial, limits

RAW = replace(BRISK, first_limit_deg=None)
MODES = {
    "unchanged": replace(RAW, bias_mrad=(0.0,) * 4),
    "adjusted": RAW,
    "turn_only": replace(BRISK, bias_mrad=(0.0,) * 4),
    "both": BRISK,
}
TRIAL = None
PROGRAMS = {
    **MODES,
    "lower": replace(BRISK, lower_mm=PLACED.lower_mm),
    "placed": PLACED,
}


def scenarios(n, seed, mixed=False):
    rng = np.random.default_rng(seed)
    for j in range(n):
        case = {
            "index": j,
            "offset": rng.uniform(-12.0, 12.0, 2).tolist(),
            "yaw_deg": rng.uniform(-8.0, 8.0),
        }
        if mixed:
            case["mu"] = rng.uniform(0.35, 0.8)
        yield case


def sweep():
    # Change the solver's tangential impedance and the object's material
    # independently. Every cell starts from the nominally filmed geometry.
    for i, ratio in enumerate((4.0, 8.0, 20.0, 50.0)):
        for j, mu in enumerate((0.35, 0.50, 0.68, 0.80)):
            yield {
                "index": i * 4 + j,
                "offset": list(OFFSET),
                "yaw_deg": 0.0,
                "impratio": ratio,
                "mu": mu,
            }


def setup(plans):
    global TRIAL
    s = Station(plans[0], visual=True, **TAIL)
    TRIAL = s, plans, Camera(s.m)


def solve(rgb, R, org, prior, Z):
    fit = free_pose(rgb, R, org, prior, Z)
    if fit is None:
        return None
    return {
        "center": fit["center"].tolist(),
        "yaw_deg": fit["yaw_deg"],
        "error_px": fit["error_px"],
    }


def report_leg(result):
    keys = (
        "physical_limits_ok",
        "human_grip_criteria",
        "continuous_grip_above_1mm",
        "goal_error_mm",
        "first_grip_ms",
        "last_grip_ms",
        "above_1mm_ms",
        "shaft_swing_deg",
        "position_estimate_error_mm",
        "max_rotation_deg",
        "rise_mm",
        "clearance_mm",
        "sticks_at_open_grip_end_mm",
        "penetration_mm",
        "peak_speed_fraction",
        "passed",
    )
    part = {k: result[k] for k in keys}
    part["pass_with_pose"] = result["passed"] and result["max_rotation_deg"] <= 20
    return part


def landing(leg):
    """Check both sides until the first table load, including the last mm."""
    force = leg["contact_force"]
    up = np.flatnonzero(leg["clearance_mm"][:-1] > 1)
    first = int(up[0]) if len(up) else len(force)
    loss = np.flatnonzero((force[first:, :2] <= 0.001).any(1))
    contact = np.flatnonzero(force[first:, 4] > 0.001)
    return {
        "first_loss_ms": float((first + loss[0]) / STEPS) if len(loss) else None,
        "first_table_ms": float((first + contact[0]) / STEPS) if len(contact) else None,
        "held_to_table": bool(
            len(contact) and (not len(loss) or loss[0] >= contact[0])
        ),
        "min_tip_clearance_mm": float(
            1000 * (leg["tips"][:, :, 2].min() - RADIUS - leg["table"][2])
        ),
        "peak_on_cube_n": float(force[:, :2].max()),
    }


def measure(m, leg, j, placement):
    measurement = report_leg(evaluate(m, leg, continuation=bool(j)))
    if placement:
        measurement.update(landing(leg))
        measurement["pass_with_pose"] &= measurement["held_to_table"]
    measurement.update(
        hand_sha256=hashlib.sha256(leg["ctrl"][:, :22].tobytes()).hexdigest(),
        state_sha256=hashlib.sha256(leg["qpos"].tobytes()).hexdigest(),
    )
    return measurement


def run(
    case,
    mode,
    placement=False,
    observer=None,
    *,
    trace=None,
    controller=None,
    trial=None,
):
    s, plans, camera = trial if trial is not None else TRIAL
    program = PROGRAMS[mode]
    s.m.opt.impratio = case.get("impratio", 8.0)
    s.m.geom("morsel").friction[0] = case.get("mu", 0.68)
    s.cube_yaw_deg = case["yaw_deg"]
    d = initial(s.m, s.opening(case["offset"]), plans[0])
    data = {
        "mode": mode,
        "index": case["index"],
        "complete": 0,
        "observations": [],
        "legs": [],
        "stop": "complete",
    }
    images = []
    previous = hand = encoders = None

    def progress(arm, targets):
        segment = advance(s.m, arm, targets, state=d)
        if trace is not None:
            trace.append((segment["qpos"], segment["ctrl"], segment["contact_force"]))
        return segment

    for j in range(program.count):
        i = j % 2
        prior, goal = (s.goal, s.prior) if i else (s.prior, s.goal)
        if j:
            start = retime(plans[i], s.fingers)[0]
            link = connect(previous, start, program.pause)
            b = progress(link, np.tile(hand[-1], (STEPS * program.pause, 1)))
            try:
                check_bridge(s.m, b)
            except AssertionError:
                data["stop"] = "bridge"
                data["bridge_speed_fraction"] = float(
                    np.max(abs(b["qvel"][:, :58]) / limits(s.m))
                )
                break
        rgb, R, org = camera.image(d.qpos)
        images.append(rgb[crop_bounds(prior, R, org)].copy())
        fit = solve(rgb, R, org, prior, s.Z)
        data["observations"].append({"R": R.tolist(), "org": org.tolist(), "fit": fit})
        if fit is None:
            data["stop"] = "image"
            break
        observed = dict(fit, center=np.asarray(fit["center"]))
        previous, hand = command(s, plans[i], prior, goal, observed, j, program)
        if controller is not None and j == program.count - 1:
            hand = controller(s.ctrl, hand, encoders, observed["yaw_deg"])
        # A matched fourth-pick experiment may branch the full integrated
        # state here, after the new camera exposure, including warm-start data.
        fork = copy.copy(d) if observer is not None and j == program.count - 1 else None
        leg = progress(previous, hand)
        if controller is not None and j == program.count - 2:
            encoders = leg["qpos"][:, HAND].copy()
        leg.update(
            center=prior,
            goal=goal,
            table=s.table,
            offset=(leg["qpos"][0, -7:-5] - prior[:2]) * 1000.0,
            shift=(observed["center"] - prior)[:2],
        )
        measurement = measure(s.m, leg, j, placement)
        if observer is not None:
            observer(s, j, fork, leg, measurement)
        data["legs"].append(measurement)
        if not measurement["pass_with_pose"]:
            data["stop"] = "transfer"
            break
        data["complete"] += 1
    return data, images


def pair(request):
    case, modes, placement = request
    return [run(case, mode, placement) for mode in modes]


def stats(results, modes):
    return {
        mode: [
            sum(d["complete"] >= j and d["mode"] == mode for d in results)
            for j in range(1, BRISK.count + 1)
        ]
        for mode in modes
    }


def experiment(fresh, physics, placed, mixed):
    if placed:
        if physics:
            return "placement_physics", ["both", "lower", "placed"]
        if mixed:
            return "placement_mixed", ["both", "lower", "placed"]
        return "placement", ["both", "placed"]
    key = "repeat_physics" if physics else "repeat_fresh" if fresh else "repeat"
    return key, ["both"] if fresh or physics else list(MODES)


def benchmark(
    n, seed, jobs, folder, fresh=False, physics=False, placed=False, mixed=False
):
    key, modes = experiment(fresh, physics, placed, mixed)
    plans = (reference(TAIL_GRIP), reference(TAIL_GRIP, reverse=True))
    cases = list(sweep()) if physics else list(scenarios(n, seed, mixed))
    n = len(cases)
    s = Station(plans[0], **TAIL)
    rows, photos = [], []
    with ProcessPoolExecutor(jobs, initializer=setup, initargs=(plans,)) as pool:
        for j, matched in enumerate(
            pool.map(pair, [(case, modes, placed) for case in cases], chunksize=1)
        ):
            for data, images in matched:
                rows.append(data)
                photos.extend(images)
            print(j + 1, stats(rows, modes), flush=True)
    doc = {
        "seed": seed,
        "n": n,
        "modes": modes,
        "scenarios": cases,
        "results": rows,
        "stats": stats(rows, modes),
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / (key + "_images.npz"),
        rgb=np.stack(photos),
        prior=s.prior,
        goal=s.goal,
        Z=s.Z,
    )
    (folder / (key + ".json")).write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
    check(folder, fresh, physics, placed, mixed)


def check(folder=OUT, fresh=False, physics=False, placed=False, mixed=False):
    key, modes = experiment(fresh, physics, placed, mixed)
    doc = json.loads((folder / (key + ".json")).read_text())
    assert modes == doc["modes"]
    n = doc["n"]
    rows = doc["results"]
    assert len(rows) == n * len(modes) and stats(rows, modes) == doc["stats"]
    assert (
        list(sweep()) if physics else list(scenarios(n, doc["seed"], mixed))
    ) == doc["scenarios"]
    with np.load(folder / (key + "_images.npz")) as z:
        photos = z["rgb"]
        centers = (z["prior"], z["goal"])
        Z = z["Z"]
    cursor = 0
    rgb = np.zeros((*SIZE[::-1], 3), np.uint8)
    for i, row in enumerate(rows):
        assert row["mode"] == modes[i % len(modes)] and row["index"] == i // len(modes)
        stop = row["stop"]
        assert stop in ("complete", "image", "transfer", "bridge")
        assert (row["complete"] == BRISK.count) == (stop == "complete")
        legs = row["legs"]
        obs = row["observations"]
        assert len(obs) == len(legs) + int(stop == "image")
        assert len(legs) == row["complete"] + int(stop == "transfer")
        for j, read in enumerate(obs):
            prior = centers[j % 2]
            R = np.array(read["R"])
            org = np.array(read["org"])
            rgb.fill(0)
            rgb[crop_bounds(prior, R, org)] = photos[cursor]
            cursor += 1
            fit = solve(rgb, R, org, prior, Z)
            assert fit == read["fit"]
            assert (fit is None) == (j >= len(legs))
        for j, v in enumerate(legs):
            if placed:
                assert v["held_to_table"] == (
                    v["first_table_ms"] is not None
                    and (
                        v["first_loss_ms"] is None
                        or v["first_loss_ms"] >= v["first_table_ms"]
                    )
                )
            assert v["pass_with_pose"] == (
                v["passed"]
                and v["max_rotation_deg"] <= 20
                and v.get("held_to_table", True)
            )
            assert v["pass_with_pose"] == (j < row["complete"])
            if v["passed"]:
                assert (
                    v["goal_error_mm"] < 6
                    and v["clearance_mm"] >= 65
                    and v["physical_limits_ok"]
                )
                assert (
                    v["human_grip_criteria"]
                    and v["above_1mm_ms"] >= 1500
                    and v["continuous_grip_above_1mm"]
                )
        if placed:
            matched = rows[i - i % len(modes)]
            assert matched["observations"][0] == obs[0]
            if legs:
                assert legs[0]["hand_sha256"] == matched["legs"][0]["hand_sha256"]
            continue
        if len(modes) > 1 and i % 2:
            first = rows[i - 1]
            assert first["observations"][:2] == obs[:2]
            assert first["legs"][:1] == legs[:1]
            if len(legs) > 1 and len(first["legs"]) > 1:
                assert first["legs"][1]["hand_sha256"] != legs[1]["hand_sha256"]
        if len(modes) > 1 and i % 4 == 2:
            assert rows[i - 2]["observations"][0] == obs[0]
    assert cursor == len(photos)
    if physics and folder == OUT:
        for cycle, mode in [(BRISK, "both"), (PLACED, "placed")]:
            if mode in modes:
                compare_film(doc, rows[modes.index(mode) :: len(modes)], folder, cycle)
    print("Verified", cursor, "exposures for", n, "starts.", doc["stats"], flush=True)


def compare_film(doc, rows, folder, cycle):
    # The nominal cell must match the uninterrupted filmed rollout, down
    # to each simulation step. Each leg includes its final state sample.
    nominal = next(
        row
        for case, row in zip(doc["scenarios"], rows, strict=True)
        if case["mu"] == 0.68 and case["impratio"] == 8.0
    )
    assert nominal["complete"] == BRISK.count
    with np.load(folder / (cycle.name + ".npz")) as z:
        states, commands = z["qpos"], z["ctrl"]
    for j, leg in enumerate(nominal["legs"]):
        start = STEPS * j * (BRISK.duration + BRISK.pause)
        end = start + STEPS * BRISK.duration
        assert (
            hashlib.sha256(states[start : end + 1].tobytes()).hexdigest()
            == leg["state_sha256"]
        )
        assert (
            hashlib.sha256(commands[start:end, :22].tobytes()).hexdigest()
            == leg["hand_sha256"]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int)
    study = p.add_mutually_exclusive_group()
    study.add_argument(
        "--fresh",
        action="store_true",
        help="Evaluate the final program on a separate set of starts",
    )
    study.add_argument(
        "--physics", action="store_true", help="Run a 4 x 4 material and solver sweep"
    )
    study.add_argument(
        "--mixed", action="store_true", help="Vary friction for paired placement tests"
    )
    p.add_argument(
        "--placed",
        action="store_true",
        help="Compare placement corrections and check the final millimetre",
    )
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--check", action="store_true")
    p.add_argument("--scratch", action="store_true")
    args = p.parse_args()
    if args.mixed and not args.placed or args.fresh and args.placed:
        p.error("Use --mixed with --placed. Use --fresh without --placed.")
    dest = CACHE if args.scratch else OUT
    if args.check:
        check(dest, args.fresh, args.physics, args.placed, args.mixed)
    elif min(args.n, args.jobs) < 1:
        p.error("Use positive sample and worker counts.")
    else:
        seed = (
            args.seed
            if args.seed is not None
            else (
                645110
                if args.mixed
                else 113298
                if args.placed
                else 805209
                if args.fresh
                else 513208
            )
        )
        benchmark(
            args.n,
            seed,
            args.jobs,
            dest,
            args.fresh,
            args.physics,
            args.placed,
            args.mixed,
        )
