"""Generate offline RL starts from actual T800 pickups, releases and coast.

Only the training harness reads the rigid state, after the control run. The
deployed policy, and the continuous full-robot tests, never read this bank.
"""

import argparse
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from hand_stack import Mission
from pass_path import GRIPS, OFFSET, Routes, pose
from pass_policy import MEASURE, OBSERVE, PROBE
from pass_skill import Exchange
from pen_lab import U0, WORK
from pick_check import cases
from pick_episode import WEIGHTS, Device, Solver, execute, score
from pick_world import MOTORS, NQ
from scipy.spatial.transform import Rotation


def extract(m, q, v, side, direction):
    """Convert one retained observation to a wrist-fixed, right-hand frame."""
    d = mj.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = v
    mj.mj_kinematics(m, d)
    p, B = pose(d, side)
    mirror = 1 - 2 * side
    R = B @ np.diag([1.0, mirror, 1.0])
    M = Rotation.from_quat(q[NQ + 3 : NQ + 7], scalar_first=True).as_matrix()
    E = np.diag([mirror * direction, 1.0, direction])
    rotation = Rotation.from_matrix(R.T @ M @ E).as_quat(scalar_first=True)
    h = MOTORS[side]
    return np.r_[
        0.0,
        q[h],
        (q[NQ : NQ + 3] - p) @ R,
        rotation,
        v[h],
        v[NQ : NQ + 3] @ R,
        mirror * v[NQ + 3 : NQ + 6] @ E,
    ]


class Probe:
    def __init__(self, routes):
        self.routes = routes

    def __call__(self, io, run, skill):
        p = skill.plan
        pas = Exchange(io, p, self.routes.get(p.shape, p.offset, p.side))
        run.enter(io.tick, "transfer", side=pas.take, direction=int(pas.direction))
        pas.transit()
        if not pas.exchange():
            run.enter(io.tick, "recover", reason="denied")
            run.enter(io.tick, "unavailable", reason="aborted")
            return True
        run.enter(io.tick, "spin", side=pas.take, direction=int(pas.direction))
        path = pas.route.depart
        from t800_dual import NATIVE

        pose = np.broadcast_to(io.current, (PROBE + 4, NQ)).copy()
        pose[:, pas.give] = path[: len(pose)]
        vel = np.gradient(pose[:, NATIVE], axis=0) * 1e3
        acc = np.gradient(vel, axis=0) * 1e3
        frames = {}
        enc = []
        begin = io.tick
        for t in range(PROBE + 1):
            packet = pas.observe(t)
            if packet is not None:
                at, _, endpoints = packet
                frames[at - begin] = endpoints
            if t in MEASURE:
                enc.append(io.feedback().q[pas.v])
            if t == PROBE:
                break
            pose[t, pas.v] = U0
            io.send(pose[t], vel[t], acc[t])
        self.frames = np.stack([frames[i] for i in OBSERVE])
        self.enc = np.stack(enc)
        run.enter(io.tick, "done")
        return True


def gather(opts, index, case):
    net = dict(np.load(opts.pick))
    io = Device()
    ik = Solver(io.model)
    ik.grips = {k: g for k, g in ik.grips.items() if k in GRIPS}
    skill = Probe(Routes(io.model))
    good = {}
    start = monotonic()
    try:
        for j, c in enumerate(case):
            io.start(c)
            run = execute(io, ik, net, Mission(pickups=1), offset=OFFSET, on_held=skill)
            io.verify()
            r = score(io, run)
            if r["success"] and run.state == "done":
                spin = run.events[-2]
                side, f = spin["side"], spin["direction"]
                x = extract(io.model, io.audit.q[-1], io.audit.v[-1], side, f)
                mass, com, mu = c["z"]
                z = np.r_[mass, f * com, mu]
                k = index + j * opts.jobs
                good[k] = {
                    "x": x,
                    "z": z,
                    "frames": skill.frames,
                    "enc": skill.enc,
                    "command": io.current[MOTORS[side]],
                    "shape": r["shape"],
                    "side": side,
                    "hardware": c["perturb"] == "hardware",
                    "id": k,
                }
            if j % 12 == 11 or j == len(case) - 1:
                print(
                    "bank",
                    index,
                    j + 1,
                    len(good),
                    round(monotonic() - start, 1),
                    flush=True,
                )
                if good:
                    save(opts.out.with_name(opts.out.stem + f"_{index}.npz"), good)
    finally:
        io.close()
    return good


def save(path, rows):
    np.savez_compressed(
        path,
        **{
            key: np.stack([rows[k][key] for k in sorted(rows)])
            for key in next(iter(rows.values()))
        },
    )


def label(results, manifest):
    """Keep opposite ballast placements of the same scene in a single fold."""
    lookup = {}
    scene = []
    for c in manifest:
        key = c["group"], c["pair"]
        scene.append(lookup.setdefault(key, len(lookup)))
    keys = results["id"].astype(int)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate start")
    if keys.min() < 0 or keys.max() >= len(manifest):
        raise ValueError("Invalid start")
    z = np.array([manifest[i]["z"] for i in keys])
    np.testing.assert_allclose(np.abs(z), np.abs(results["z"]), atol=1.0e-8, rtol=0.0)
    np.testing.assert_array_equal(
        [manifest[i]["perturb"] == "hardware" for i in keys], results["hardware"]
    )
    return dict(results, scene=np.asarray(scene, dtype=np.int32)[keys])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=905017)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--pick", type=Path, default=WEIGHTS)
    p.add_argument("--label", type=Path, help="Attach paired folds to a previous bank")
    p.add_argument("--out", type=Path, default=WORK / "passed.npz")
    opts = p.parse_args()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    data = cases(
        opts.seed,
        {"opposite": opts.pairs, "mixed": 2 * opts.pairs, "hardware": opts.pairs // 2},
    )
    rng = np.random.default_rng(opts.seed)
    rng.shuffle(data)
    if opts.label:
        with np.load(opts.label) as z:
            items = label(dict(z), data)
        np.savez_compressed(opts.out, **items)
        print(len(items["id"]), len(np.unique(items["scene"])))
        return
    with mp.get_context("spawn").Pool(opts.jobs) as workers:
        batches = workers.starmap(
            gather, [(opts, j, data[j :: opts.jobs]) for j in range(opts.jobs)]
        )
    all_rows = {k: v for a in batches for k, v in a.items()}
    save(opts.out, all_rows)
    with np.load(opts.out) as z:
        items = label(dict(z), data)
    np.savez_compressed(opts.out, **items)
    print("retained", len(all_rows), "/", len(data))


if __name__ == "__main__":
    main()
