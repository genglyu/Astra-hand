"""Independent paired simulations. Hold out every perturbation seed from optimization."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import profile
from edge import draw, load
from fruit import initial_pose, motion_args, play, specimen
from weighted import OUTPUT, POLICIES, POLICY, build, trial

ITEMS = ("ball", "apple")


def setup(task, variant=None, simple=False, five=False):
    global props, pen, net, protocols
    protocols = (
        {k: motion_args(profile(k + "_simple")) for k in ITEMS} if simple else {}
    )
    if variant or five:
        config = profile("apple_five") if five else json.loads(variant.read_text())
        protocols["apple"] = motion_args(config)
    if task in ("props", "orientation"):
        props = {name: specimen(name) for name in ITEMS}
    else:
        pen = {pads: build("binary" if pads else "blind") for pads in (True, False)}
        net = load(POLICY)


def prop_run(args):
    k, d, ratio, mu, turn, camera_seed = args
    m = copy(props[k])
    m.body("item").mass[:] *= ratio
    m.body("item").inertia[:] *= ratio
    m.geom("skin").friction[0] = mu
    mj.mj_setConst(m, mj.MjData(m))
    r, data = play(
        k,
        m=m,
        delta=d,
        rotation=turn,
        camera_seed=camera_seed,
        **protocols.get(k, {}),
    )
    if data["penetration_m"][0] > 0:
        raise ValueError("Initial interpenetration")
    if turn is not None:
        r["yaw_deg"] = float(np.degrees(turn[0]))
        r["initial_depth_mm"] = float(data["penetration_m"][0] * 1e3)
    r.update(delta_mm=(d * 1e3).tolist(), friction=mu)
    return r


def pen_run(args):
    seed, delta, mass, mu = args
    result = []
    for mode in POLICIES:
        m = copy(pen[mode == "binary"])
        p = m.body("pen")
        p.inertia[:] *= mass / 14.0
        p.mass[0] = mass * 0.001
        m.geom("barrel").friction[0] = mu
        mj.mj_setConst(m, mj.MjData(m))
        r, _ = trial(m, net, mode, seed=seed, delta=delta)
        r["delta"] = delta.tolist()
        result.append(r)
    return result


def save(name, report):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / (name + ".json")).write_text(json.dumps(report, indent=1) + "\n")
    print(name, report["summary"], flush=True)


def props_batch(
    pool, n, seed, orientation=False, variant=None, optical=False, five=False
):
    rng = np.random.default_rng(seed)
    starts = rng.uniform(-0.001, 0.001, (n, 3))
    mass = rng.uniform(0.95, 1.05, n)
    mu = rng.uniform(0.74, 0.82, n)
    inputs = [starts, mass, mu]
    discarded = 0
    if orientation:
        yaw = rng.uniform(-np.pi, np.pi, n)
        inputs.append(np.column_stack((yaw, np.zeros((n, 2)))))
    else:
        inputs.append([None] * n)
    for k in ("apple",) if orientation or variant or optical or five else ITEMS:
        m = specimen(k)
        skin = m.geom("skin").id
        # Condition on viable placements without using any trajectory outcome.
        # Leave sampled material, mass and yaw fixed on a placement retry.
        for i in range(n):
            for attempt in range(128):
                d = initial_pose(m, starts[i], inputs[-1][i] if orientation else None)
                mj.mj_fwdPosition(m, d)
                if not any(skin in c.geom and c.dist < 0 for c in d.contact):
                    break
                starts[i] = rng.uniform(-0.001, 0.001, 3)
                discarded += 1
            else:
                raise ValueError("Cannot initialize a free prop")
        jobs = [
            (k, *case, seed * 1000 + i if optical else None)
            for i, case in enumerate(zip(*inputs))
        ]
        rows = pool.map(prop_run, jobs, chunksize=2)
        turns = [r["turns"] for r in rows]
        summary = {
            "retained": sum(r["retained"] for r in rows),
            "two_turns": sum(r["passed"] for r in rows),
            "within_quarter_turn": sum(
                r["retained"] and abs(r["turns"] - 2) < 0.25 for r in rows
            ),
            "turns_p05_p50_p95": np.percentile(turns, [5, 50, 95]).tolist(),
        }
        name = (
            k
            + ("_variant" if variant else "")
            + ("_camera" if optical else "")
            + ("_orientation" if orientation else "_bench")
        )
        save(
            name,
            {
                "seed": seed,
                "n": n,
                "summary": summary,
                "trials": rows,
                "placement_retries": discarded,
                "variant": variant.name if variant else None,
            },
        )


def place_case(x):
    results = []
    for mode in ("blind", "joint", "vision"):
        r, _ = trial(pen[False], net, mode, axial_error_mm=x)
        results.append(r)
    return results


def place_batch(pool):
    values = np.arange(-3.0, 3.1, 0.25)
    rows = pool.map(place_case, values)
    summary = {
        r["policy"]: [float(x) for x, row in zip(values, rows) if row[j]["passed"]]
        for j, r in enumerate(rows[0])
    }
    save(
        "placement",
        {"axial_error_mm": values.tolist(), "trials": rows, "summary": summary},
    )


def pen_batch(pool, n, seed):
    rng = np.random.default_rng(seed + 1)
    mass = rng.uniform(13, 15, n)
    mu = rng.uniform(0.65, 0.75, n)
    delta = draw(n, seed)
    t = time.monotonic()
    rows = []
    cases = [(seed * 1000 + i, *c) for i, c in enumerate(zip(delta, mass, mu))]
    for results in pool.imap(pen_run, cases):
        rows.append(results)
        if len(rows) % 32 == 0 or len(rows) == n:
            passed = np.array([[r["passed"] for r in row] for row in rows])
            totals = dict(zip(POLICIES, passed.sum(0).tolist()))
            print(round(time.monotonic() - t, 1), len(rows), totals, flush=True)
    summary = {}
    for j, mode in enumerate(POLICIES):
        hit = passed[:, j]
        baseline = passed[:, 0]
        summary[mode] = {
            "passed": int(hit.sum()),
            "rescued_vs_blind": int((hit & ~baseline).sum()),
            "lost_vs_blind": int((~hit & baseline).sum()),
        }
    save(
        "weighted_bench",
        {
            "seed": seed,
            "n": n,
            "model_sha256": hashlib.sha256(POLICY.read_bytes()).hexdigest(),
            "summary": summary,
            "trials": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("props", "weighted", "orientation", "placement"))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--n", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--variant", type=Path, help="Evaluate alternative apple coefficients"
    )
    p.add_argument(
        "--camera", action="store_true", help="Enable optical braking of the apple"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--simple", action="store_true")
    p.add_argument("--five", action="store_true")
    opt = p.parse_args()
    if opt.five and (
        opt.task not in ("props", "orientation") or opt.variant or opt.simple
    ):
        p.error("Use --five for props or orientation without another profile")
    if opt.simple and (opt.task not in ("props", "orientation") or opt.variant):
        p.error("Use --simple for props or orientation without --variant")
    OUTPUT = opt.out or OUTPUT / (
        "five" if opt.five else ("simple" if opt.simple else "")
    )
    if opt.camera and opt.task not in ("orientation", "props"):
        p.error("--camera expects orientation or props")
    if opt.variant and opt.task not in ("props", "orientation"):
        p.error("--variant expects props or orientation")
    if opt.jobs < 1 or (opt.n is not None and opt.n < 1):
        p.error("Use positive counts")
    with mp.get_context("spawn").Pool(
        opt.jobs,
        initializer=setup,
        initargs=(opt.task, opt.variant, opt.simple, opt.five),
    ) as pool:
        if opt.task == "placement":
            place_batch(pool)
        elif opt.task == "orientation":
            props_batch(
                pool,
                opt.n or 256,
                91107 if opt.seed is None else opt.seed,
                True,
                opt.variant,
                opt.camera,
                opt.five,
            )
        elif opt.task == "props":
            props_batch(
                pool,
                opt.n or 256,
                82729 if opt.seed is None else opt.seed,
                False,
                opt.variant,
                opt.camera,
                opt.five,
            )
        else:
            pen_batch(pool, opt.n or 512, 61817 if opt.seed is None else opt.seed)
