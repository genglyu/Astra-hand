"""Branch from successful, nominal Dex5-S drops. Supply the pinned upstream unitree/ path."""

import argparse
import csv
import hashlib
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from runpy import run_path

import mujoco as mj
import numpy as np

SEEDS = (*range(845230, 845239), 845240, 845242, 845275)
HASHES = {
    "365b.py": "03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b",
    "eval.py": "9130a1f182bdc7e12cc4635c536236ebbe925ad14209e1d6a874ff2af6d86205",
    "scene.npz": "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc",
}
STATE = mj.mjtState.mjSTATE_INTEGRATION


def run_case(args):
    root, seed = args
    spec = importlib.util.spec_from_file_location("upstream", root / "eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    play = run_path(str(root / "365b.py"))["play"]
    with np.load(root / "scene.npz") as s:
        m = mj.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
        static, dynamic, speed = s["static"], s["dynamic"], s["speed"].item()
    diff = static - dynamic
    m.dof_frictionloss[:22] = static
    d = mj.MjData(m)
    eye = ev.drop(m, d, seed)
    intro, loop = play(eye)
    # Direction along palm X and fixed height code select pose 0 at tick 0.
    poses = play([0, 0, 18.299 / 139.94, 1, 0, 0])[1][::6]
    ids = [poses.index(row) for row in loop]
    assert not intro and len(ids) == 48 and all(ids.count(i) == 6 for i in range(8))
    assert m.opt.timestep == 0.005 and m.nq == 29
    pen = m.ngeom - 1
    r, half = m.geom_size[pen, :2]

    def step():
        m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
        mj.mj_step(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError((seed, d.time))

    def metrics(q):
        a = ev.axis(q[:, 25:])
        z = a[:, 2]
        bottom = q[:, 24] - r * np.sqrt(np.maximum(0, 1 - z * z)) - half * abs(z)
        hits = np.flatnonzero(bottom <= 0)
        end = hits[0] if len(hits) else len(q)
        line = a[:end, 0] + 1j * a[:end, 1]
        turns = abs((line[:-1].conj() * line[1:]).imag.sum()) / (2 * np.pi)
        return bool(len(hits)), turns, a

    snapshots = []
    trace = np.empty((12001, 29))
    trace[0] = d.qpos
    free = longest = palm = finger = both = 0
    gap = gap_start = 0
    error = 0.0
    no_geom = geom_gap = max_geom_gap = 0
    no_force_ends = 0
    force = np.empty(6)
    for i in range(12000):
        tick = (i // 4) % 48
        d.ctrl[::2] = loop[tick]
        step()
        trace[i + 1] = d.qpos
        # mj_step contact and acceleration data belong to the pre-integration state.
        if i >= 400:
            supports = set()
            for j, c in enumerate(d.contact):
                if pen in c.geom and c.efc_address >= 0:
                    mj.mj_contactForce(m, d, j, force)
                    if force[0] > 1e-6:
                        body = m.geom_bodyid[sum(c.geom) - pen]
                        assert body > 0
                        supports.add("palm" if body == 1 else "finger")
            if not np.any(d.contact.geom == pen):
                no_geom += 1
                geom_gap += 1
                max_geom_gap = max(max_geom_gap, geom_gap)
            else:
                geom_gap = 0
            if not supports:
                if 1920 < i <= 2112 and i % 4 == 0 and ids[tick] != ids[tick - 1]:
                    no_force_ends += 1
                free += 1
                gap += 1
                error = max(error, np.linalg.norm(d.qacc[22:25] - m.opt.gravity))
                if gap > longest:
                    longest = gap
                    gap_start = i + 1 - gap
            else:
                gap = 0
                if len(supports) == 2:
                    both += 1
                elif "palm" in supports:
                    palm += 1
                else:
                    finger += 1
        # Save the last state of each tick, BEFORE the next command.
        if 1920 <= i < 2112 and i % 4 == 3:
            state = np.empty(mj.mj_stateSize(m, STATE))
            mj.mj_getState(m, d, state, STATE)
            elapsed = 1
            while ids[tick - elapsed] == ids[tick]:
                elapsed += 1
            snapshots.append((i + 1, ids[tick], elapsed, state))
    hit, turns, axis = metrics(trace)
    assert not hit and turns >= 10 and free + palm + both + finger == 11600
    assert len({(p, e) for _, p, e, _ in snapshots}) == 48
    g = gap_start
    spin = np.degrees(np.arccos(np.clip(axis[g] @ axis[g + longest], -1, 1)))
    summary = {
        "seed": seed,
        "turns": round(turns, 5),
        "free_steps": free,
        "no_force_ends": no_force_ends,
        "no_geom_steps": no_geom,
        "max_no_geom_ms": 5 * max_geom_gap,
        "palm_only": palm,
        "fingers_only": finger,
        "both": both,
        "max_free_ms": longest * 5,
        "start_ms": g * 5,
        "free_axis_deg": round(spin, 3),
        "max_free_acc_error": round(float(error), 8),
    }
    holds = []
    for index, pose, elapsed, state in snapshots:
        mj.mj_setState(m, d, state, STATE)
        q = np.empty((401, 29))
        q[0] = d.qpos
        v = np.empty((400, 6))
        for j in range(400):
            step()
            q[j + 1] = d.qpos
            v[j] = d.qvel[22:]
        hit, _, a = metrics(q)
        lin = np.linalg.norm(v[-100:, :3], axis=1).max()
        ang = np.linalg.norm(v[-100:, 3:], axis=1).max()
        shift = 1000 * np.linalg.norm(q[:, 22:25] - q[0, 22:25], axis=1).max()
        tilt = np.degrees(np.arccos(np.clip(a @ a[0], -1, 1))).max()
        holds.append(
            {
                "seed": seed,
                "time_ms": index * 5,
                "pose": pose,
                "elapsed_ms": elapsed * 20,
                "fell": int(hit),
                "settled": int(not hit and lin < 0.01 and ang < 0.1),
                "near": int(not hit and shift < 5 and tilt < 5),
                "max_mm": round(shift, 4),
                "max_deg": round(tilt, 4),
                "tail_mm_s": round(lin * 1000, 4),
                "tail_rad_s": round(ang, 5),
            }
        )
    # Same hand and pen state at the end of pose 7. Compare four command periods.
    index, _, _, state = next(s for s in snapshots if s[1:3] == (7, 6))
    tests = []
    for mode, factor in [
        ("step", 1),
        ("step", 2),
        ("step", 17),
        ("ramp", 4),
        ("ramp", 8),
        ("ramp", 17),
        ("reset_pen", 1),
    ]:
        mj.mj_setState(m, d, state, STATE)
        accelerations = []
        count = 24 * factor
        q = np.empty((32 * count + 1, 29))
        q[0] = d.qpos
        for j in range(len(q) - 1):
            k = (j // count) % 8
            if mode == "reset_pen" and j % count == 0:
                d.qvel[22:] = 0
                d.qacc_warmstart[:] = 0
            if mode == "ramp":
                w = ((j % count) // 4 + 1) / (count // 4)
                d.ctrl[::2] = (1 - w) * np.array(poses[k - 1]) + w * np.array(poses[k])
            else:
                d.ctrl[::2] = poses[k]
            step()
            q[j + 1] = d.qpos
            accelerations.append(
                np.linalg.norm(d.qacc[22:25]) / np.linalg.norm(m.opt.gravity)
            )
        if mode == "step" and factor == 1:
            np.testing.assert_array_equal(q, trace[index : index + len(q)])
        hit, turns, _ = metrics(q)
        tests.append(
            {
                "seed": seed,
                "start_ms": index * 5,
                "mode": mode,
                "factor": factor,
                "p95_acc_g": round(float(np.quantile(accelerations, 0.95)), 4)
                if not hit
                else "",
                "fell": int(hit),
                "turns": round(turns, 5),
            }
        )
    return summary, holds, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    for name, expected in HASHES.items():
        if hashlib.sha256((args.root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run_case, [(args.root.resolve(), seed) for seed in SEEDS]))
    for i, name in enumerate(("support", "holds", "timing")):
        data = [r[0] for r in rows] if not i else [x for r in rows for x in r[i]]
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
